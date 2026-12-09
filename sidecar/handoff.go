package main

// Hand-off rules: what the gate admits of a worker's engine request. The field
// lists match policy/handoff_fields.txt.

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"math"
	"runtime"
	"slices"
	"strings"
	"sync"
)

const (
	rawViewExtension = 3 // vLLM's msgpack extension for an inline array

	maxRequestMessageBytes = 4 << 20
	maxFeatureItems        = 64
	maxTensorDimensions    = 8
	maxTensorNesting       = 4
	maxFeatureFields       = 64
	maxLayoutBatch         = 4096
	maxConnectionRequests  = 256
	maxPoolingRequests     = 2048
	maxChoices             = 1024
	maxChoiceBytes         = 1024
	maxGrammarBytes        = 64 << 10
	maxGrammarNesting      = 16
	maxConstraintBytes     = 256 << 10
	maxConstraintNesting   = 64
	maxLogitBias           = 100.0
	requiredRequestFields  = 9
	promptTokenElementType = "<i4"

	// Tensors are digested in blocks of this size.
	digestBlockBytes = 4 << 20
)

// The sizes of the sampler's lists in vLLM; they match engine_limits.txt.
const (
	engineAllowedTokens = 1024
	engineBiasedTokens  = 1024
	engineStopTokens    = 128
	engineScoredTokens  = 256
)

// digestSlots bounds how many blocks are digested at once, across requests.
var digestSlots = make(chan struct{}, runtime.GOMAXPROCS(0))

// requestFields are the positions of vLLM's engine request, in wire order.
const (
	fieldRequestID = iota
	fieldPromptTokenIDs
	fieldFeatures
	fieldSamplingParams
	fieldPoolingParams
	fieldArrivalTime
	fieldLoraRequest
	fieldCacheSalt
	fieldDataParallelRank
	fieldPromptEmbeds
	fieldPromptIsTokenIDs
	fieldClientIndex
	fieldCurrentWave
	fieldPriority
	fieldTraceHeaders
	fieldResumable
	fieldExternalRequestID
	fieldReasoningEnded
	fieldReasoningParserArguments
	fieldAbortImmediately
	fieldSessionID
	fieldKVHints
	fieldBlockHashes
	requestFieldCount
)

// unusedRequestFields must be absent or nil.
var unusedRequestFields = []int{
	fieldLoraRequest, fieldDataParallelRank, fieldPromptEmbeds, fieldPromptIsTokenIDs,
	fieldTraceHeaders, fieldKVHints, fieldBlockHashes,
}

// plainRequestFields have no rule of their own and hold plain values.
var plainRequestFields = []int{
	fieldRequestID, fieldResumable, fieldExternalRequestID, fieldReasoningEnded,
	fieldReasoningParserArguments, fieldAbortImmediately, fieldSessionID,
}

// tensorElementBytes lists the element types a feature tensor may have.
var tensorElementBytes = map[string]int{
	"bool": 1, "uint8": 1, "int8": 1, "int16": 2, "int32": 4, "int64": 8,
	"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8,
}

var featureModalities = []string{"audio", "image", "video"}

// The fields of vLLM's multimodal item and of its placeholder position.
var (
	featureFields  = []string{"data", "modality", "identifier", "mm_position", "mm_hash", "skip_mm_cache", "is_metadata_only"}
	positionFields = []string{"offset", "length", "is_embed"}
)

// realtimeTask is vLLM's task name for a model that takes its input in turns.
const realtimeTask = "realtime"

// generationTasks are vLLM's task names for a model that generates.
var generationTasks = []string{"generate", "transcription", realtimeTask}

// handoffLimits is what only the started engine knows about itself.
type handoffLimits struct {
	maxModelLen int64
	// maxTokenID is the tokenizer's highest id; vocabularySize can be smaller.
	maxTokenID     int64
	vocabularySize int64
	// The most banned token sequences of a request, and their tokens in all.
	maxBannedSequences int64
	maxBannedTokens    int64
	// generates is set when the model serves a task that generates.
	generates bool
	// regexConstraints is false when the server refuses regex constraints.
	regexConstraints bool
	// Unread output held per connection; bytes per scored token and position.
	outputCap      int64
	scoredEntry    int64
	scoredPosition int64
}

// connectionRequests is the most requests one connection may add: more to a
// model that only pools, which answers each in one pass.
func (l *handoffLimits) connectionRequests() int {
	if l.generates {
		return maxConnectionRequests
	}
	return maxPoolingRequests
}

// workerRequests is what the gate remembers about one worker's connection.
type workerRequests struct {
	ids map[string]bool
	// asked is what the worker's request asked for, once its token is shown.
	bound bool
	asked admission
	// added counts the bytes of every request the connection has added.
	added   int64
	greeted bool
	// id names the connection's request in the log of stage times.
	id string
}

func newWorkerRequests() *workerRequests {
	return &workerRequests{ids: map[string]bool{}}
}

type handoffError struct{ reason string }

func (e *handoffError) Error() string { return e.reason }

func refuseHandoff(format string, arguments ...any) error {
	return &handoffError{reason: fmt.Sprintf(format, arguments...)}
}

// handoff carries the state of checking one engine request.
type handoff struct {
	limits *handoffLimits
	parts  []framePart
	used   []bool
	// salt is the cache salt the gate gives the request, empty for none.
	salt string
}

// admitRequest checks the parts of an ADD frame and returns those to forward.
func (l *handoffLimits) admitRequest(parts []framePart, now float64, worker *workerRequests) ([]framePart, error) {
	if len(parts) == 0 {
		return nil, refuseHandoff("an engine request needs a message")
	}
	message, _ := parts[0].whole()
	if parts[0].size() > maxRequestMessageBytes {
		return nil, refuseHandoff("engine request message is larger than %d bytes", maxRequestMessageBytes)
	}
	decoded, err := decodePack(message)
	if err != nil {
		return nil, refuseHandoff("engine request: %v", err)
	}
	check := &handoff{limits: l, parts: parts, used: make([]bool, len(parts)), salt: worker.asked.cacheSalt}
	check.used[0] = true
	request, err := check.request(decoded, now)
	if err != nil {
		return nil, err
	}
	if index := slices.Index(check.used, false); index >= 0 {
		return nil, refuseHandoff("buffer %d is not used by the request", index)
	}
	if !worker.bound {
		return nil, &handoffError{reason: errNoToken.Error()}
	}
	var size int64
	for _, part := range parts {
		size += part.size()
	}
	if err := worker.record(request.items[fieldRequestID].text(), size, l.connectionRequests()); err != nil {
		return nil, err
	}
	// Priority and cache salt are what the sidecar read, not what the worker sent.
	request.items[fieldPriority] = packInteger(worker.asked.priority)
	request.items[fieldCacheSalt] = packValue{}
	if worker.asked.cacheSalt != "" {
		request.items[fieldCacheSalt] = packText(worker.asked.cacheSalt)
	}
	forwarded := make([]framePart, len(parts))
	copy(forwarded, parts)
	forwarded[0] = framePart{appendPack(make([]byte, 0, len(message)+64), request)}
	return forwarded, nil
}

// record counts a request of size bytes that a connection adds under an id.
func (w *workerRequests) record(id string, size int64, most int) error {
	switch {
	case !w.ids[id] && len(w.ids) >= most:
		return refuseHandoff("a connection may add at most %d requests", most)
	case size > maxFrameBytes-w.added:
		return refuseHandoff("a connection may add at most %d bytes in all", int64(maxFrameBytes))
	}
	w.ids[id] = true
	w.added += size
	return nil
}

func (h *handoff) request(decoded packValue, now float64) (packValue, error) {
	if decoded.kind != packArray || len(decoded.items) < requiredRequestFields || len(decoded.items) > requestFieldCount {
		return packValue{}, refuseHandoff("engine request has an unknown layout")
	}
	fields := make([]packValue, requestFieldCount)
	copy(fields, decoded.items)
	for _, index := range unusedRequestFields {
		if !fields[index].isNil() {
			return packValue{}, refuseHandoff("engine request field %d is not accepted", index)
		}
	}
	tokens, err := h.promptTokens(fields[fieldPromptTokenIDs])
	if err != nil {
		return packValue{}, err
	}
	if fields[fieldFeatures], err = h.features(fields[fieldFeatures]); err != nil {
		return packValue{}, err
	}
	if sampling := fields[fieldSamplingParams]; !sampling.isNil() {
		if err := h.samplingParams(sampling, tokens); err != nil {
			return packValue{}, err
		}
	}
	if pooling := fields[fieldPoolingParams]; !pooling.isNil() {
		if err := h.poolingParams(pooling); err != nil {
			return packValue{}, err
		}
	}
	for _, index := range plainRequestFields {
		if err := plain(h, fields[index]); err != nil {
			return packValue{}, refuseHandoff("engine request field %d %v", index, err)
		}
	}
	fields[fieldArrivalTime] = packValue{kind: packFloat, float: now}
	fields[fieldClientIndex] = packInteger(0)
	fields[fieldCurrentWave] = packInteger(0)
	// The gate writes every position; a switch a worker left out is off.
	for _, index := range []int{fieldResumable, fieldAbortImmediately} {
		if fields[index].isNil() {
			fields[index] = packValue{kind: packBool}
		}
	}
	return packValue{kind: packArray, items: fields}, nil
}

// promptTokens checks the prompt token array and returns its length.
func (h *handoff) promptTokens(value packValue) (int64, error) {
	elementType, shape, part, err := h.array(value)
	if err != nil {
		return 0, refuseHandoff("prompt_token_ids: %v", err)
	}
	if elementType != promptTokenElementType || len(shape) != 1 || shape[0] < 1 || shape[0] > h.limits.maxModelLen {
		return 0, refuseHandoff("prompt_token_ids must be 1 to %d 32-bit token ids", h.limits.maxModelLen)
	}
	data, contiguous := part.whole()
	if !contiguous || int64(len(data)) != shape[0]*4 {
		return 0, refuseHandoff("prompt_token_ids does not match its length")
	}
	for offset := 0; offset < len(data); offset += 4 {
		// One unsigned comparison refuses negative ids too.
		if int64(binary.LittleEndian.Uint32(data[offset:])) > h.limits.maxTokenID {
			return 0, refuseHandoff("prompt_token_ids has a token id outside the vocabulary")
		}
	}
	return shape[0], nil
}

// array reads vLLM's array: element type, shape, inline bytes or a part index.
func (h *handoff) array(value packValue) (string, []int64, framePart, error) {
	if value.kind != packArray || len(value.items) != 3 || value.items[0].kind != packString || value.items[1].kind != packArray {
		return "", nil, nil, errors.New("not an array")
	}
	dimensions := value.items[1].items
	if len(dimensions) > maxTensorDimensions {
		return "", nil, nil, errors.New("too many dimensions")
	}
	shape := make([]int64, len(dimensions))
	for index, dimension := range dimensions {
		if dimension.kind != packInt || dimension.integer < 0 || dimension.integer > math.MaxInt32 {
			return "", nil, nil, errors.New("bad dimension")
		}
		shape[index] = dimension.integer
	}
	var data framePart
	switch source := value.items[2]; {
	case source.kind == packExtension && source.extension == rawViewExtension:
		data = framePart{source.bytes}
	case source.kind == packInt && source.integer > 0 && source.integer < int64(len(h.parts)):
		if h.used[source.integer] {
			return "", nil, nil, errors.New("buffer is used twice")
		}
		h.used[source.integer] = true
		data = h.parts[source.integer]
	default:
		return "", nil, nil, errors.New("bad data reference")
	}
	return value.items[0].text(), shape, data, nil
}

// tensor reads a feature tensor and feeds what identifies it to digest.
func (h *handoff) tensor(value packValue, digest *featureDigest) error {
	elementType, shape, data, err := h.array(value)
	if err != nil {
		return fmt.Errorf("tensor: %v", err)
	}
	width, known := tensorElementBytes[elementType]
	if !known {
		return fmt.Errorf("tensor type %q is not accepted", elementType)
	}
	elements := int64(1)
	for _, dimension := range shape {
		if dimension != 0 && elements > math.MaxInt64/dimension {
			return errors.New("tensor is too large")
		}
		elements *= dimension
	}
	if elements > math.MaxInt64/int64(width) || elements*int64(width) != data.size() {
		return errors.New("tensor does not match its shape")
	}
	if elementType == "bool" {
		for _, chunk := range data {
			if !booleans(chunk) {
				return errors.New("tensor has a boolean that is neither 0 nor 1")
			}
		}
	}
	digest.array(elementType, shape, data)
	return nil
}

// booleans reports whether every byte is 0 or 1.
func booleans(data []byte) bool {
	for _, value := range data {
		if value > 1 {
			return false
		}
	}
	return true
}

// featureDigest names a multimodal item by what it contains.
type featureDigest struct {
	sum hash.Hash
}

// saltMark comes before a cache salt in a digest; no text is that long.
const saltMark = -1

// newFeatureDigest starts an item's digest, with its cache salt if it has one.
func newFeatureDigest(modality, salt string) *featureDigest {
	digest := &featureDigest{sum: sha256.New()}
	digest.text(modality)
	if salt != "" {
		digest.number(saltMark)
		digest.text(salt)
	}
	return digest
}

func (d *featureDigest) text(text string) {
	d.number(int64(len(text)))
	d.sum.Write([]byte(text))
}

func (d *featureDigest) number(number int64) {
	var encoded [8]byte
	binary.LittleEndian.PutUint64(encoded[:], uint64(number))
	d.sum.Write(encoded[:])
}

// array adds an array to the digest as the digests of its blocks, in order.
func (d *featureDigest) array(elementType string, shape []int64, data framePart) {
	d.text(elementType)
	d.number(int64(len(shape)))
	for _, dimension := range shape {
		d.number(dimension)
	}
	var blocks [][]byte
	for _, chunk := range data {
		for len(chunk) > 0 {
			size := min(len(chunk), digestBlockBytes)
			blocks = append(blocks, chunk[:size])
			chunk = chunk[size:]
		}
	}
	sums := make([][sha256.Size]byte, len(blocks))
	if len(blocks) == 1 {
		sums[0] = sha256.Sum256(blocks[0])
	} else {
		var pending sync.WaitGroup
		for index := range blocks {
			pending.Add(1)
			digestSlots <- struct{}{}
			go func() {
				defer func() { <-digestSlots; pending.Done() }()
				sums[index] = sha256.Sum256(blocks[index])
			}()
		}
		pending.Wait()
	}
	d.number(int64(len(blocks)))
	for index := range blocks {
		d.sum.Write(sums[index][:])
	}
}

func (d *featureDigest) identifier() packValue {
	return packText(hex.EncodeToString(d.sum.Sum(nil)))
}

// features checks multimodal items and replaces their identifiers by digests.
func (h *handoff) features(value packValue) (packValue, error) {
	if value.isNil() {
		return value, nil
	}
	if value.kind != packArray || len(value.items) > maxFeatureItems {
		return packValue{}, refuseHandoff("mm_features must be a short list")
	}
	items := make([]packValue, len(value.items))
	for index, item := range value.items {
		checked, err := h.feature(item)
		if err != nil {
			return packValue{}, err
		}
		items[index] = checked
	}
	return packValue{kind: packArray, items: items}, nil
}

func (h *handoff) feature(item packValue) (packValue, error) {
	if item.kind != packMap {
		return packValue{}, refuseHandoff("a multimodal item must be a map")
	}
	for _, entry := range item.entries {
		if !slices.Contains(featureFields, entry.key.text()) {
			return packValue{}, refuseHandoff("multimodal item field %q is not accepted", entry.key.text())
		}
	}
	modality, _ := item.lookup("modality")
	if modality.kind != packString || !slices.Contains(featureModalities, modality.text()) {
		return packValue{}, refuseHandoff("multimodal item has an unknown modality")
	}
	digest := newFeatureDigest(modality.text(), h.salt)
	data, _ := item.lookup("data")
	if data.kind != packMap || len(data.entries) == 0 || len(data.entries) > maxFeatureFields {
		return packValue{}, refuseHandoff("multimodal item must carry its data")
	}
	names := make([]string, 0, len(data.entries))
	for _, entry := range data.entries {
		if entry.key.kind != packString {
			return packValue{}, refuseHandoff("multimodal field names must be strings")
		}
		names = append(names, entry.key.text())
	}
	// The digest does not depend on the order of the fields.
	slices.Sort(names)
	for _, name := range names {
		element, _ := data.lookup(name)
		digest.text(name)
		if err := h.featureElement(element, digest); err != nil {
			return packValue{}, refuseHandoff("multimodal field %q: %v", name, err)
		}
	}
	position, _ := item.lookup("mm_position")
	if err := h.featurePosition(position, digest); err != nil {
		return packValue{}, err
	}
	// Whether vLLM's cache of processed media keeps the item. The item carries
	// its data either way.
	skipCache, _ := item.lookup("skip_mm_cache")
	if !skipCache.isNil() && skipCache.kind != packBool {
		return packValue{}, refuseHandoff("skip_mm_cache must be a boolean")
	}
	// An item that only describes its layout has its content taken from
	// elsewhere by its identifier.
	if layoutOnly, _ := item.lookup("is_metadata_only"); !layoutOnly.isNil() && (layoutOnly.kind != packBool || layoutOnly.boolean) {
		return packValue{}, refuseHandoff("a multimodal item must be encoded from its own data")
	}
	identifier := digest.identifier()
	checked := packValue{kind: packMap, entries: []packEntry{
		{packText("data"), data},
		{packText("modality"), modality},
		{packText("identifier"), identifier},
		{packText("mm_position"), position},
		{packText("mm_hash"), identifier},
		{packText("skip_mm_cache"), packValue{kind: packBool, boolean: skipCache.boolean}},
		{packText("is_metadata_only"), packValue{kind: packBool}},
	}}
	return checked, nil
}

func (h *handoff) featureElement(element packValue, digest *featureDigest) error {
	if element.kind != packMap || len(element.entries) != 2 {
		return errors.New("must have data and a layout")
	}
	data, hasData := element.lookup("data")
	layout, hasLayout := element.lookup("field")
	if !hasData || !hasLayout {
		return errors.New("must have data and a layout")
	}
	if data.isNil() {
		return errors.New("must carry its data")
	}
	if err := h.nestedTensors(data, digest, 0); err != nil {
		return err
	}
	return checkFeatureLayout(layout, tensorRank(data), digest)
}

// tensorRank returns the rank of the first tensor in a field's data, or 0.
func tensorRank(value packValue) int {
	if value.kind != packArray || len(value.items) == 0 {
		return 0
	}
	if value.items[0].kind == packString {
		return len(value.items[1].items)
	}
	return tensorRank(value.items[0])
}

func (h *handoff) nestedTensors(value packValue, digest *featureDigest, depth int) error {
	switch {
	case value.kind == packInt:
		digest.text("int")
		digest.number(value.integer)
		return nil
	case value.kind == packFloat:
		digest.text("float")
		digest.number(int64(math.Float64bits(value.float)))
		return nil
	case value.kind != packArray:
		return errors.New("must hold tensors")
	case len(value.items) > 0 && value.items[0].kind == packString:
		return h.tensor(value, digest)
	case depth >= maxTensorNesting:
		return errors.New("nests too deeply")
	}
	digest.text("list")
	digest.number(int64(len(value.items)))
	for _, item := range value.items {
		if err := h.nestedTensors(item, digest, depth+1); err != nil {
			return err
		}
	}
	return nil
}

// featureLayouts are vLLM's layouts of a field's tensor and their arguments.
var featureLayouts = map[string][]string{
	"batched": {"keep_on_cpu"},
	"flat":    {"keep_on_cpu", "slices", "dim"},
	"shared":  {"keep_on_cpu", "batch_size"},
}

func checkFeatureLayout(layout packValue, rank int, digest *featureDigest) error {
	if layout.kind != packArray || len(layout.items) != 2 || layout.items[0].kind != packString || layout.items[1].kind != packMap {
		return refuseHandoff("multimodal layout is malformed")
	}
	name, arguments := layout.items[0].text(), layout.items[1]
	accepted := featureLayouts[name]
	if accepted == nil {
		return refuseHandoff("multimodal layout %q is not accepted", name)
	}
	digest.text(name)
	for _, entry := range arguments.entries {
		argument := entry.key.text()
		if !slices.Contains(accepted, argument) {
			return refuseHandoff("multimodal layout argument %q is not accepted", argument)
		}
		digest.text(argument)
		switch argument {
		case "keep_on_cpu":
			if entry.value.kind != packBool {
				return refuseHandoff("keep_on_cpu must be a boolean")
			}
			digest.number(boolNumber(entry.value.boolean))
		case "slices":
			if err := checkSlices(entry.value, digest, 0); err != nil {
				return err
			}
		case "dim":
			if entry.value.kind != packInt || entry.value.integer < 0 || entry.value.integer >= int64(max(rank, 1)) {
				return refuseHandoff("multimodal layout joins along a dimension the data does not have")
			}
			digest.number(entry.value.integer)
		default:
			if entry.value.kind != packInt || entry.value.integer < 1 || entry.value.integer > maxLayoutBatch {
				return refuseHandoff("multimodal layout argument %q is out of range", argument)
			}
			digest.number(entry.value.integer)
		}
	}
	return nil
}

func boolNumber(value bool) int64 {
	if value {
		return 1
	}
	return 0
}

// checkSlices accepts nested lists of [start, stop, step], integer or nil.
func checkSlices(value packValue, digest *featureDigest, depth int) error {
	if value.kind != packArray || len(value.items) == 0 || depth > maxTensorNesting {
		return refuseHandoff("multimodal slices are malformed")
	}
	leaf := len(value.items) == 3
	for _, item := range value.items {
		leaf = leaf && (item.isNil() || item.kind == packInt)
	}
	digest.number(int64(len(value.items)))
	for _, item := range value.items {
		switch {
		case !leaf:
			if err := checkSlices(item, digest, depth+1); err != nil {
				return err
			}
		case item.isNil():
			digest.text("nil")
		case item.integer < math.MinInt32 || item.integer > math.MaxInt32:
			return refuseHandoff("multimodal slice is out of range")
		default:
			digest.number(item.integer)
		}
	}
	if leaf && !value.items[2].isNil() && value.items[2].integer == 0 {
		return refuseHandoff("multimodal slice has a step of zero")
	}
	return nil
}

// featurePosition checks an item's position and digests its length and mask.
func (h *handoff) featurePosition(position packValue, digest *featureDigest) error {
	if position.kind != packMap {
		return refuseHandoff("mm_position must be a map")
	}
	for _, entry := range position.entries {
		if !slices.Contains(positionFields, entry.key.text()) {
			return refuseHandoff("mm_position field %q is not accepted", entry.key.text())
		}
	}
	offset, _ := position.lookup("offset")
	length, _ := position.lookup("length")
	if offset.kind != packInt || length.kind != packInt {
		return refuseHandoff("mm_position must have an offset and a length")
	}
	mask, _ := position.lookup("is_embed")
	if !mask.isNil() {
		elementType, shape, part, err := h.array(mask)
		data, contiguous := part.whole()
		if err != nil || elementType != "bool" || len(shape) != 1 || shape[0] != length.integer ||
			!contiguous || int64(len(data)) != length.integer {
			return refuseHandoff("is_embed must be one boolean per placeholder token")
		}
		if !booleans(data) {
			return refuseHandoff("is_embed must be one boolean per placeholder token")
		}
		digest.text("mask")
		digest.sum.Write(data)
	}
	digest.text("length")
	digest.number(length.integer)
	return nil
}

type fieldCheck func(h *handoff, value packValue) error

// plain accepts a value made of plain values: no binary and no extension.
func plain(_ *handoff, value packValue) error {
	if !isPlain(value) {
		return errors.New("must be made of plain values")
	}
	return nil
}

func isPlain(value packValue) bool {
	switch value.kind {
	case packBinary, packExtension:
		return false
	case packArray:
		return !slices.ContainsFunc(value.items, func(item packValue) bool { return !isPlain(item) })
	case packMap:
		return !slices.ContainsFunc(value.entries, func(entry packEntry) bool { return !isPlain(entry.key) || !isPlain(entry.value) })
	}
	return true
}

func nilOr(check fieldCheck) fieldCheck {
	return func(h *handoff, value packValue) error {
		if value.isNil() {
			return nil
		}
		return check(h, value)
	}
}

func onlyNil(_ *handoff, value packValue) error {
	if !value.isNil() {
		return errors.New("is not accepted")
	}
	return nil
}

func onlyTrue(_ *handoff, value packValue) error {
	if value.kind != packBool || !value.boolean {
		return errors.New("must be true")
	}
	return nil
}

func number(value packValue) (float64, bool) {
	switch value.kind {
	case packInt:
		return float64(value.integer), true
	case packFloat:
		return value.float, !math.IsNaN(value.float) && !math.IsInf(value.float, 0)
	}
	return 0, false
}

func floatBetween(low, high float64) fieldCheck {
	return func(_ *handoff, value packValue) error {
		if parsed, ok := number(value); !ok || parsed < low || parsed > high {
			return fmt.Errorf("must be a number from %g to %g", low, high)
		}
		return nil
	}
}

func intBetween(low, high int64) fieldCheck {
	return func(_ *handoff, value packValue) error {
		if value.kind != packInt || value.integer < low || value.integer > high {
			return fmt.Errorf("must be an integer from %d to %d", low, high)
		}
		return nil
	}
}

// logitID accepts a token id that indexes the logits.
func logitID(h *handoff, value packValue) error {
	return intBetween(0, h.limits.vocabularySize-1)(h, value)
}

func listOf(limit int, check fieldCheck) fieldCheck {
	return func(h *handoff, value packValue) error {
		if value.kind != packArray || len(value.items) > limit {
			return fmt.Errorf("must be a list of at most %d entries", limit)
		}
		for _, item := range value.items {
			if err := check(h, item); err != nil {
				return err
			}
		}
		return nil
	}
}

func shortText(limit int) fieldCheck {
	return func(_ *handoff, value packValue) error {
		if value.kind != packString || len(value.bytes) > limit {
			return fmt.Errorf("must be a string of at most %d bytes", limit)
		}
		return nil
	}
}

func emptyMap(_ *handoff, value packValue) error {
	if value.kind != packMap || len(value.entries) != 0 {
		return errors.New("is not accepted")
	}
	return nil
}

func logitBias(h *handoff, value packValue) error {
	if value.kind != packMap || len(value.entries) > engineBiasedTokens {
		return fmt.Errorf("must be a map of at most %d entries", engineBiasedTokens)
	}
	for _, entry := range value.entries {
		if err := logitID(h, entry.key); err != nil {
			return errors.New("keys must be token ids")
		}
		if err := floatBetween(-maxLogitBias, maxLogitBias)(h, entry.value); err != nil {
			return err
		}
	}
	return nil
}

// allowedTokens accepts a list that leaves the sampler something to pick.
func allowedTokens(h *handoff, value packValue) error {
	if value.kind == packArray && len(value.items) == 0 {
		return errors.New("must not be empty")
	}
	return listOf(engineAllowedTokens, logitID)(h, value)
}

// bannedSequences bounds how many sequences are banned and their tokens in all.
func bannedSequences(h *handoff, value packValue) error {
	if value.kind != packArray || int64(len(value.items)) > h.limits.maxBannedSequences {
		return fmt.Errorf("must be a list of at most %d sequences", h.limits.maxBannedSequences)
	}
	var tokens int64
	for _, sequence := range value.items {
		if err := listOf(int(h.limits.maxBannedTokens), logitID)(h, sequence); err != nil {
			return err
		}
		if len(sequence.items) == 0 {
			return errors.New("must not have an empty sequence")
		}
		tokens += int64(len(sequence.items))
	}
	if tokens > h.limits.maxBannedTokens {
		return fmt.Errorf("must have at most %d tokens in all", h.limits.maxBannedTokens)
	}
	return nil
}

// repetitionDetection accepts the three numbers within the policy's bounds.
func repetitionDetection(h *handoff, value packValue) error {
	if err := checkMap(h, value, map[string]fieldCheck{
		"max_pattern_size": intBetween(0, maxRepetitionPattern),
		"min_pattern_size": intBetween(0, maxRepetitionPattern),
		"min_count":        intBetween(0, maxRepetitionCount),
	}); err != nil {
		return err
	}
	longest, _ := value.lookup("max_pattern_size")
	shortest, _ := value.lookup("min_pattern_size")
	count, _ := value.lookup("min_count")
	if shortest.integer > longest.integer {
		return errors.New(`"min_pattern_size" must be at most "max_pattern_size"`)
	}
	if longest.integer > 0 && count.integer < minRepetitionCount {
		return fmt.Errorf(`"min_count" must be at least %d`, minRepetitionCount)
	}
	return nil
}

// samplingFields is every field of vLLM's sampling parameters and its check.
var samplingFields = map[string]fieldCheck{
	"n":                             plain,
	"presence_penalty":              plain,
	"frequency_penalty":             plain,
	"repetition_penalty":            plain,
	"temperature":                   plain,
	"watermarking":                  plain,
	"top_p":                         plain,
	"top_k":                         plain,
	"min_p":                         plain,
	"seed":                          plain,
	"stop":                          plain,
	"stop_token_ids":                nilOr(listOf(engineStopTokens, logitID)),
	"ignore_eos":                    plain,
	"max_tokens":                    plain,
	"min_tokens":                    plain,
	"logprobs":                      plain,
	"prompt_logprobs":               plain,
	"prompt_logprob_token_ids":      onlyNil,
	"prompt_logprob_start":          plain,
	"logprob_token_ids":             nilOr(listOf(engineScoredTokens, logitID)),
	"flat_logprobs":                 plain,
	"detokenize":                    plain,
	"skip_special_tokens":           plain,
	"spaces_between_special_tokens": plain,
	"include_stop_str_in_output":    plain,
	"output_kind":                   plain,
	"stream_interval":               plain,
	"skip_clone":                    plain,
	"output_text_buffer_length":     plain,
	"_eos_token_id":                 plain,
	"_all_stop_token_ids":           listOf(engineStopTokens, logitID),
	"_watermarking_skipped":         plain,
	"_stop_token_ids_set":           listOf(engineStopTokens, logitID),
	"structured_outputs":            nilOr(structuredOutputs),
	"logit_bias":                    nilOr(logitBias),
	"allowed_token_ids":             nilOr(allowedTokens),
	"extra_args":                    nilOr(emptyMap),
	"bad_words":                     plain,
	"_bad_words_token_ids":          nilOr(bannedSequences),
	"_detokenize_logprobs":          onlyTrue,
	"skip_reading_prefix_cache":     plain,
	"thinking_token_budget":         plain,
	"repetition_detection":          nilOr(repetitionDetection),
	"routed_experts_prompt_start":   plain,
	"trace_decode_token_ids":        onlyNil,
}

// structuredOutputFields is every field of vLLM's structured output request.
var structuredOutputFields = map[string]fieldCheck{
	"json":                          nilOr(jsonConstraint),
	"regex":                         nilOr(regexConstraint),
	"choice":                        nilOr(choices),
	"grammar":                       nilOr(grammar),
	"json_object":                   plain,
	"disable_any_whitespace":        plain,
	"disable_additional_properties": plain,
	"whitespace_pattern":            nilOr(regexConstraint),
	"structural_tag":                nilOr(jsonText),
	"_backend":                      plain,
	"_backend_was_auto":             plain,
}

// samplingParams checks sampling parameters; tokens is the prompt's length.
func (h *handoff) samplingParams(value packValue, tokens int64) error {
	if tokens >= h.limits.maxModelLen {
		return refuseHandoff("prompt_token_ids must be fewer than %d token ids for a model that generates", h.limits.maxModelLen)
	}
	if err := checkMap(h, value, samplingFields); err != nil {
		return refuseHandoff("sampling parameter %v", err)
	}
	for _, together := range []fieldCheck{stopTokens, scoredTokens} {
		if err := together(h, value); err != nil {
			return refuseHandoff("sampling parameter %v", err)
		}
	}
	// A prompt's scores come back in one frame, which has to fit outputCap.
	if scored, _ := value.lookup("prompt_logprobs"); !scored.isNil() && scored.integer != 0 {
		each := scored.integer
		if each < 0 {
			each = h.limits.vocabularySize
		}
		// Divided out, not multiplied: each may be any number.
		room := h.limits.outputCap/tokens - h.limits.scoredPosition
		if room < 0 || each >= room/h.limits.scoredEntry {
			return refuseHandoff("sampling parameter \"prompt_logprobs\" asks for more about this prompt than one answer can carry")
		}
	}
	return nil
}

// stopTokens checks that a request's own stop tokens are in the full list,
// and that the set the engine stops on holds none but the request's own.
func stopTokens(_ *handoff, sampling packValue) error {
	own, _ := sampling.lookup("stop_token_ids")
	all, _ := sampling.lookup("_all_stop_token_ids")
	listed := make(map[int64]bool, len(all.items))
	for _, token := range all.items {
		listed[token.integer] = true
	}
	stops := make(map[int64]bool, len(own.items))
	for _, token := range own.items {
		if !listed[token.integer] {
			return errors.New(`"stop_token_ids" must be among "_all_stop_token_ids"`)
		}
		stops[token.integer] = true
	}
	set, _ := sampling.lookup("_stop_token_ids_set")
	for _, token := range set.items {
		if !stops[token.integer] {
			return errors.New(`"_stop_token_ids_set" must be among "stop_token_ids"`)
		}
	}
	return nil
}

// scoredTokens ties the number of scored tokens to the list of them.
func scoredTokens(_ *handoff, sampling packValue) error {
	listed, _ := sampling.lookup("logprob_token_ids")
	count, _ := sampling.lookup("logprobs")
	if !listed.isNil() && !count.isNil() && count.integer != int64(len(listed.items)) {
		return errors.New(`"logprobs" must be the length of "logprob_token_ids"`)
	}
	return nil
}

func checkMap(h *handoff, value packValue, fields map[string]fieldCheck) error {
	if value.kind != packMap {
		return errors.New("set must be a map")
	}
	for _, entry := range value.entries {
		check := fields[entry.key.text()]
		if entry.key.kind != packString || check == nil {
			return fmt.Errorf("%q is not known", entry.key.text())
		}
		if err := check(h, entry.value); err != nil {
			return fmt.Errorf("%q %v", entry.key.text(), err)
		}
	}
	return nil
}

func structuredOutputs(h *handoff, value packValue) error {
	return checkMap(h, value, structuredOutputFields)
}

func regexConstraint(h *handoff, value packValue) error {
	if !h.limits.regexConstraints {
		return errors.New("is switched off on this server")
	}
	return pattern(h, value)
}

func pattern(_ *handoff, value packValue) error {
	if value.kind != packString {
		return errors.New("must be a string")
	}
	return boundPattern(value.text())
}

func grammar(_ *handoff, value packValue) error {
	if value.kind != packString || len(value.bytes) > maxGrammarBytes {
		return fmt.Errorf("must be a string of at most %d bytes", maxGrammarBytes)
	}
	if strings.TrimSpace(value.text()) == "" {
		return errors.New("must not be blank")
	}
	return boundNesting(value.text())
}

// choices accepts a list that has something to choose from.
func choices(h *handoff, value packValue) error {
	if value.kind == packArray && len(value.items) == 0 {
		return errors.New("must not be empty")
	}
	return listOf(maxChoices, shortText(maxChoiceBytes))(h, value)
}

// jsonConstraint accepts a JSON schema as an object or as JSON text.
func jsonConstraint(h *handoff, value packValue) error {
	if value.kind == packString {
		return jsonText(h, value)
	}
	if len(appendPack(nil, value)) > maxConstraintBytes {
		return fmt.Errorf("must take at most %d bytes", maxConstraintBytes)
	}
	return boundConstraint(value, 0)
}

// jsonText accepts JSON text whose content passes the same bounds.
func jsonText(_ *handoff, value packValue) error {
	if value.kind != packString || len(value.bytes) > maxConstraintBytes {
		return fmt.Errorf("must be a string of at most %d bytes", maxConstraintBytes)
	}
	if err := rejectDuplicateKeys(value.bytes); err != nil {
		return err
	}
	if err := boundJSONNesting(value.bytes); err != nil {
		return err
	}
	var document any
	if err := json.Unmarshal(value.bytes, &document); err != nil {
		return errors.New("must be JSON")
	}
	return inspectPatterns(document)
}

func boundJSONNesting(text []byte) error {
	depth, inString, escaped := 0, false, false
	for _, character := range text {
		switch {
		case escaped:
			escaped = false
		case inString:
			escaped = character == '\\'
			inString = character != '"'
		case character == '"':
			inString = true
		case character == '{' || character == '[':
			depth++
			if depth > maxConstraintNesting {
				return fmt.Errorf("nests deeper than %d levels", maxConstraintNesting)
			}
		case character == '}' || character == ']':
			depth--
		}
	}
	return nil
}

// boundConstraint bounds the patterns and the nesting of a msgpack schema.
func boundConstraint(value packValue, depth int) error {
	if depth > maxConstraintNesting {
		return fmt.Errorf("nests deeper than %d levels", maxConstraintNesting)
	}
	switch value.kind {
	case packArray:
		for _, item := range value.items {
			if err := boundConstraint(item, depth+1); err != nil {
				return err
			}
		}
	case packMap:
		for _, entry := range value.entries {
			if entry.key.kind != packString {
				return errors.New("keys must be strings")
			}
			key := entry.key.text()
			if entry.value.kind == packString && slices.Contains(patternFields, key) {
				if err := boundPattern(entry.value.text()); err != nil {
					return err
				}
			}
			if entry.value.kind == packMap && key == "patternProperties" {
				for _, property := range entry.value.entries {
					if err := boundPattern(property.key.text()); err != nil {
						return err
					}
				}
			}
			if err := boundConstraint(entry.value, depth+1); err != nil {
				return err
			}
		}
	case packFloat:
		if math.IsNaN(value.float) || math.IsInf(value.float, 0) {
			return errors.New("has a number that is not finite")
		}
	case packBinary, packExtension:
		return errors.New("has a value that is not JSON")
	}
	return nil
}

// poolingFields are the positions of vLLM's pooling parameters, in wire order.
const (
	poolingUseActivation = iota
	poolingDimensions
	poolingStepTagID
	poolingReturnedTokenIDs
	poolingTask
	poolingRequiresTokenIDs
	poolingSkipReadingPrefixCache
	poolingLateInteraction
	poolingExtraArguments
	poolingOutputKind
	poolingLateChunking
	poolingFieldCount
)

// poolingParams checks vLLM's pooling parameters, which arrive by position.
func (h *handoff) poolingParams(value packValue) error {
	if value.kind != packArray || len(value.items) > poolingFieldCount {
		return refuseHandoff("pooling parameters have an unknown layout")
	}
	for index, field := range value.items {
		check := plain
		if index == poolingLateInteraction {
			check = onlyNil
		}
		if err := check(h, field); err != nil {
			return refuseHandoff("pooling parameter %d %v", index, err)
		}
	}
	return nil
}

// admitAbort re-encodes the one part of an ABORT frame, a list of request ids.
func admitAbort(parts []framePart) ([]framePart, error) {
	if len(parts) != 1 {
		return nil, refuseHandoff("an abort carries one list")
	}
	names, _ := parts[0].whole()
	decoded, err := decodePack(names)
	if err != nil || decoded.kind != packArray || !isPlain(decoded) {
		return nil, refuseHandoff("an abort carries a list of request ids")
	}
	return []framePart{{appendPack(nil, decoded)}}, nil
}
