package main

import (
	"bufio"
	"bytes"
	"encoding/hex"
	"maps"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

const testArrival = 1234.5

// testLimits describes an engine that also serves realtime sessions.
var testLimits = handoffLimits{
	maxModelLen:        4096,
	maxTokenID:         49279,
	vocabularySize:     49280,
	maxBannedSequences: 128,
	maxBannedTokens:    1024,
	generates:          true,
	regexConstraints:   true,
	outputCap:          256 << 20,
	scoredEntry:        8,
	scoredPosition:     4,
}

// admitOnce admits a request as the first on a connection that has its token.
func admitOnce(limits handoffLimits, parts []framePart) ([]framePart, error) {
	worker := newWorkerRequests()
	worker.bound = true
	return limits.admitRequest(parts, testArrival, worker)
}

// fixture loads an engine request vLLM encoded: a frame part per line, in hex.
func fixture(t *testing.T, name string) []framePart {
	t.Helper()
	return fixtureFile(t, name)
}

func fixtureFile(t testing.TB, name string) []framePart {
	t.Helper()
	file, err := os.Open(filepath.Join("policy", "testdata", "handoff", name+".hex"))
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	var parts []framePart
	scanner := bufio.NewScanner(file)
	scanner.Buffer(nil, 1<<24)
	for scanner.Scan() {
		part, err := hex.DecodeString(scanner.Text())
		if err != nil {
			t.Fatal(err)
		}
		parts = append(parts, framePart{part})
	}
	return parts
}

// altered returns the fixture with change applied to its decoded request.
func altered(t *testing.T, name string, change func(request *packValue)) []framePart {
	t.Helper()
	parts := fixture(t, name)
	request, err := decodePack(parts[0][0])
	if err != nil {
		t.Fatal(err)
	}
	change(&request)
	parts[0] = framePart{appendPack(nil, request)}
	return parts
}

func setKey(target *packValue, name string, value packValue) {
	for index, entry := range target.entries {
		if entry.key.text() == name {
			target.entries[index].value = value
			return
		}
	}
	target.entries = append(target.entries, packEntry{key: packText(name), value: value})
}

func entry(target *packValue, name string) *packValue {
	for index, candidate := range target.entries {
		if candidate.key.text() == name {
			return &target.entries[index].value
		}
	}
	return nil
}

func packList(items ...packValue) packValue { return packValue{kind: packArray, items: items} }

// packCounted returns a list of count different token ids.
func packCounted(count int) packValue {
	items := make([]packValue, count)
	for index := range items {
		items[index] = packInteger(int64(index))
	}
	return packList(items...)
}

// packIndexed returns a map from count different token ids to a number.
func packIndexed(count int) packValue {
	entries := make([]packEntry, count)
	for index := range entries {
		entries[index] = packEntry{packInteger(int64(index)), packInteger(1)}
	}
	return packObject(entries...)
}

func packRepeated(count int, item packValue) packValue {
	items := make([]packValue, count)
	for index := range items {
		items[index] = item
	}
	return packList(items...)
}

func packObject(entries ...packEntry) packValue { return packValue{kind: packMap, entries: entries} }

func packTrue() packValue { return packValue{kind: packBool, boolean: true} }

func firstFeature(request *packValue) *packValue { return &request.items[fieldFeatures].items[0] }

func featureField(request *packValue, name string) *packValue {
	return entry(entry(firstFeature(request), "data"), name)
}

func TestFixturesAreAdmitted(t *testing.T) {
	for _, name := range []string{"text", "long", "schema", "image", "pooling"} {
		parts := fixture(t, name)
		forwarded, err := admitOnce(testLimits, parts)
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		request, err := decodePack(forwarded[0][0])
		if err != nil {
			t.Fatalf("%s: forwarded request does not decode: %v", name, err)
		}
		if request.items[fieldArrivalTime].float != testArrival {
			t.Errorf("%s: arrival time was not replaced", name)
		}
		for index := 1; index < len(parts); index++ {
			if !bytes.Equal(parts[index][0], forwarded[index][0]) {
				t.Errorf("%s: buffer %d changed", name, index)
			}
		}
	}
}

func TestIdentifierIsDerivedFromContent(t *testing.T) {
	identifier := func(parts []framePart) string {
		t.Helper()
		forwarded, err := admitOnce(testLimits, parts)
		if err != nil {
			t.Fatal(err)
		}
		request, _ := decodePack(forwarded[0][0])
		feature := firstFeature(&request)
		name, hash := entry(feature, "identifier").text(), entry(feature, "mm_hash").text()
		if name != hash || len(name) != 64 {
			t.Fatalf("identifier %q and hash %q are not one digest", name, hash)
		}
		return name
	}
	original := identifier(fixture(t, "image"))
	renamed := identifier(altered(t, "image", func(request *packValue) {
		setKey(firstFeature(request), "identifier", packText("another-callers-item"))
		setKey(firstFeature(request), "mm_hash", packText("another-callers-item"))
	}))
	if renamed != original {
		t.Error("the identifier a worker sent changed the result")
	}
	reordered := identifier(altered(t, "image", func(request *packValue) {
		data := entry(firstFeature(request), "data")
		data.entries[0], data.entries[1] = data.entries[1], data.entries[0]
	}))
	if reordered != original {
		t.Error("field order changed the identifier")
	}
	changed := fixture(t, "image")
	changed[1][0][0] ^= 0x01
	if identifier(changed) == original {
		t.Error("different pixels kept the identifier")
	}
}

func TestAnItemsSwitchesAreChecked(t *testing.T) {
	forwarded := func(change func(feature *packValue)) packValue {
		t.Helper()
		parts, err := admitOnce(testLimits, altered(t, "image", func(request *packValue) { change(firstFeature(request)) }))
		if err != nil {
			t.Fatal(err)
		}
		request, _ := decodePack(parts[0][0])
		feature := *firstFeature(&request)
		var names []string
		for _, field := range feature.entries {
			names = append(names, field.key.text())
		}
		if !slices.Equal(names, featureFields) {
			t.Fatalf("a forwarded item has the fields %v", names)
		}
		return feature
	}
	without := func(name string) func(*packValue) {
		return func(feature *packValue) {
			feature.entries = slices.DeleteFunc(feature.entries, func(field packEntry) bool { return field.key.text() == name })
		}
	}
	for name, test := range map[string]struct {
		change func(feature *packValue)
		skips  bool
	}{
		"as vLLM writes it":           {func(*packValue) {}, false},
		"kept out of the cache":       {func(feature *packValue) { setKey(feature, "skip_mm_cache", packTrue()) }, true},
		"without a cache switch":      {without("skip_mm_cache"), false},
		"with a cache switch of none": {func(feature *packValue) { setKey(feature, "skip_mm_cache", packValue{}) }, false},
		"without a layout switch":     {without("is_metadata_only"), false},
	} {
		feature := forwarded(test.change)
		skips, layoutOnly := entry(&feature, "skip_mm_cache"), entry(&feature, "is_metadata_only")
		if skips.kind != packBool || skips.boolean != test.skips {
			t.Errorf("%s: the cache switch was forwarded as %+v", name, *skips)
		}
		if layoutOnly.kind != packBool || layoutOnly.boolean {
			t.Errorf("%s: the item was forwarded as one that only describes its layout", name)
		}
	}
}

func TestAnItemsIdentifierDependsOnTheCacheSalt(t *testing.T) {
	// The identifier of the image fixture without a salt.
	const unsalted = "b71a14b5fc5b8ff8a160a7285d194fb2f2de6225e5bce62bdf61fa5f4a55e8af"
	identifier := func(salt string, parts []framePart) string {
		t.Helper()
		worker := newWorkerRequests()
		worker.bound, worker.asked = true, admission{cacheSalt: salt}
		forwarded, err := testLimits.admitRequest(parts, testArrival, worker)
		if err != nil {
			t.Fatal(err)
		}
		request, _ := decodePack(forwarded[0][0])
		feature := firstFeature(&request)
		name, hash := entry(feature, "identifier").text(), entry(feature, "mm_hash").text()
		if name != hash {
			t.Fatalf("identifier %q and hash %q are not one digest", name, hash)
		}
		return name
	}
	one := identifier("one-callers-salt", fixture(t, "image"))
	if identifier("one-callers-salt", fixture(t, "image")) != one {
		t.Error("the same item under the same salt got two identifiers")
	}
	if identifier("another-callers-salt", fixture(t, "image")) == one {
		t.Error("the same item under two salts kept one identifier")
	}
	if none := identifier("", fixture(t, "image")); none == one || none != unsalted {
		t.Errorf("an item of a request without a salt was named %s", none)
	}
	// The salt is the one the gate gives the request, whatever the worker wrote.
	own := altered(t, "image", func(request *packValue) { request.items[fieldCacheSalt] = packText("one-callers-salt") })
	if identifier("", own) != unsalted {
		t.Error("a salt the worker wrote changed the identifier")
	}
}

func TestHostileRequestsAreRefused(t *testing.T) {
	deepPattern := strings.Repeat("(", maxPatternNesting+1) + "a" + strings.Repeat(")", maxPatternNesting+1)
	deepSchema := packText("leaf")
	for range maxConstraintNesting + 2 {
		deepSchema = packObject(packEntry{packText("items"), deepSchema})
	}
	deepTag := strings.Repeat(`{"a":`, maxConstraintNesting+2) + "1" + strings.Repeat("}", maxConstraintNesting+2)
	sampling := func(name string, value packValue) func(*packValue) {
		return func(request *packValue) { setKey(&request.items[fieldSamplingParams], name, value) }
	}
	constraint := func(name string, value packValue) func(*packValue) {
		return func(request *packValue) {
			setKey(entry(&request.items[fieldSamplingParams], "structured_outputs"), name, value)
		}
	}
	field := func(index int, value packValue) func(*packValue) {
		return func(request *packValue) { request.items[index] = value }
	}
	cases := []struct {
		name    string
		fixture string
		change  func(request *packValue)
	}{
		{"unknown sampling parameter", "text", sampling("logits_processors", packList())},
		{"extra arguments", "text", sampling("extra_args", packObject(packEntry{packText("kv_transfer_params"), packTrue()}))},
		{"stop token outside the vocabulary", "text", sampling("stop_token_ids", packList(packInteger(testLimits.maxTokenID+1)))},
		{"stop token of the set outside the vocabulary", "text", sampling("_stop_token_ids_set", packList(packInteger(testLimits.maxTokenID+1)))},
		{"too many stop tokens in the set", "text", sampling("_stop_token_ids_set", packCounted(engineStopTokens+1))},
		{"no stop token set", "text", sampling("_stop_token_ids_set", packValue{})},
		{"scores without the text of their tokens", "text", sampling("_detokenize_logprobs", packValue{kind: packBool})},
		{"a tensor for the score formatting flag", "text", sampling("_detokenize_logprobs", packValue{kind: packBinary, bytes: []byte{1}})},
		{"prompt logprob table", "text", sampling("prompt_logprob_token_ids", packList(packText("<i4"), packList(packInteger(0)), packInteger(1)))},
		{"deep pattern", "schema", constraint("regex", packText(deepPattern))},
		{"long pattern", "schema", constraint("regex", packText(strings.Repeat("a", maxPatternBytes+1)))},
		{"deep pattern inside a schema", "schema", constraint("json", packObject(packEntry{packText("pattern"), packText(deepPattern)}))},
		{"deep pattern as a property name", "schema", constraint("json", packObject(packEntry{packText("patternProperties"), packObject(packEntry{packText(deepPattern), packTrue()})}))},
		{"deeply nested schema", "schema", constraint("json", deepSchema)},
		{"deeply nested schema text", "schema", constraint("json", packText(deepTag))},
		{"deeply nested structural tag", "schema", constraint("structural_tag", packText(deepTag))},
		{"structural tag with a repeated key", "schema", constraint("structural_tag", packText(`{"a":1,"a":2}`))},
		{"unknown constraint field", "schema", constraint("plugin", packTrue())},
		{"adapter", "text", field(fieldLoraRequest, packObject())},
		{"prompt embeddings", "text", field(fieldPromptEmbeds, packList(packText("float32"), packList(packInteger(0)), packInteger(1)))},
		{"block hashes", "text", field(fieldBlockHashes, packList())},
		{"trace headers", "text", field(fieldTraceHeaders, packObject())},
		{"cache hints", "text", field(fieldKVHints, packObject())},
		{"missing prompt", "text", field(fieldPromptTokenIDs, packValue{})},
		{"prompt of another element type", "text", func(request *packValue) {
			request.items[fieldPromptTokenIDs].items[0] = packText("<i8")
		}},
		{"token id outside the vocabulary", "text", func(request *packValue) {
			copy(request.items[fieldPromptTokenIDs].items[2].bytes, []byte{0xff, 0xff, 0xff, 0x7f})
		}},
		{"negative token id", "text", func(request *packValue) {
			copy(request.items[fieldPromptTokenIDs].items[2].bytes, []byte{0xff, 0xff, 0xff, 0xff})
		}},
		{"item without data", "image", func(request *packValue) { setKey(firstFeature(request), "data", packValue{}) }},
		{"item of an unknown modality", "image", func(request *packValue) { setKey(firstFeature(request), "modality", packText("prompt_embeds")) }},
		{"item with an extra field", "image", func(request *packValue) { setKey(firstFeature(request), "lora", packTrue()) }},
		{"item that only describes its layout", "image", func(request *packValue) { setKey(firstFeature(request), "is_metadata_only", packTrue()) }},
		{"item whose layout switch is a number", "image", func(request *packValue) { setKey(firstFeature(request), "is_metadata_only", packInteger(0)) }},
		{"item whose cache switch is a number", "image", func(request *packValue) { setKey(firstFeature(request), "skip_mm_cache", packInteger(1)) }},
		{"unknown layout", "image", func(request *packValue) {
			entry(featureField(request, "num_patches"), "field").items[0] = packText("__init__")
		}},
		{"unknown layout argument", "image", func(request *packValue) {
			setKey(&entry(featureField(request, "num_patches"), "field").items[1], "modality", packText("image"))
		}},
		{"tensor of an unknown element type", "image", func(request *packValue) {
			entry(featureField(request, "pixel_values"), "data").items[0] = packText("complex64")
		}},
		{"tensor that does not match its shape", "image", func(request *packValue) {
			entry(featureField(request, "pixel_values"), "data").items[1].items[0] = packInteger(3)
		}},
		{"two tensors sharing a buffer", "image", func(request *packValue) {
			entry(featureField(request, "pixel_attention_mask"), "data").items[2] = entry(featureField(request, "pixel_values"), "data").items[2]
		}},
		{"mask shorter than the placeholder", "image", func(request *packValue) {
			setKey(entry(firstFeature(request), "mm_position"), "length", packInteger(9))
		}},
		{"slice with a step of zero", "image", func(request *packValue) {
			arguments := &entry(featureField(request, "pixel_values"), "field").items[1]
			setKey(arguments, "slices", packList(packList(packList(packInteger(0), packInteger(2), packInteger(0)))))
		}},
		{"oversized schema", "schema", constraint("json", packObject(packEntry{packText("description"), packText(strings.Repeat("a", maxConstraintBytes))}))},
		{"empty slices", "image", func(request *packValue) {
			setKey(&entry(featureField(request, "pixel_values"), "field").items[1], "slices", packList())
		}},
		{"empty slices below a slice", "image", func(request *packValue) {
			setKey(&entry(featureField(request, "pixel_values"), "field").items[1], "slices",
				packList(packList(packInteger(0), packInteger(2), packValue{}), packList()))
		}},
		{"layout joined along a dimension the tensor lacks", "image", func(request *packValue) {
			setKey(&entry(featureField(request, "pixel_values"), "field").items[1], "dim", packInteger(4))
		}},
		{"layout with a negative dimension", "image", func(request *packValue) {
			setKey(&entry(featureField(request, "pixel_values"), "field").items[1], "dim", packInteger(-1))
		}},
		{"field without data", "image", func(request *packValue) {
			setKey(featureField(request, "num_patches"), "data", packValue{})
		}},
		{"boolean tensor with other bytes", "image", func(request *packValue) {
			setKey(featureField(request, "num_patches"), "data", packList(packText("bool"), packList(packInteger(2)),
				packValue{kind: packExtension, extension: rawViewExtension, bytes: []byte{1, 2}}))
		}},
		{"array where a field holds a plain value", "text", sampling("seed", inlineTensor("int64", 1, 0, 0, 0, 0, 0, 0, 0))},
		{"too many biased tokens", "text", sampling("logit_bias", packIndexed(engineBiasedTokens+1))},
		{"biased token beyond the logits", "text", sampling("logit_bias", packObject(packEntry{packInteger(testLimits.vocabularySize), packInteger(1)}))},
		{"too many allowed tokens", "text", sampling("allowed_token_ids", packCounted(engineAllowedTokens+1))},
		{"no allowed tokens", "text", sampling("allowed_token_ids", packList())},
		{"allowed token beyond the logits", "text", sampling("allowed_token_ids", packList(packInteger(testLimits.vocabularySize)))},
		{"too many stop tokens", "text", sampling("stop_token_ids", packCounted(engineStopTokens+1))},
		{"too many stop tokens in all", "text", sampling("_all_stop_token_ids", packCounted(engineStopTokens+1))},
		{"too many scored tokens", "text", sampling("logprob_token_ids", packCounted(engineScoredTokens+1))},
		{"too many banned sequences", "text", sampling("_bad_words_token_ids", packRepeated(int(testLimits.maxBannedSequences)+1, packList(packInteger(1))))},
		{"too many banned tokens", "text", sampling("_bad_words_token_ids", packRepeated(2, packCounted(int(testLimits.maxBannedTokens)/2+1)))},
	}
	for _, test := range cases {
		parts := altered(t, test.fixture, test.change)
		_, err := admitOnce(testLimits, parts)
		if err == nil {
			t.Errorf("%s was admitted", test.name)
		}
		t.Logf("%s: %v", test.name, err)
	}
}

func TestTensorBytesAreChecked(t *testing.T) {
	extra := append(fixture(t, "text"), framePart{{1, 2, 3, 4}})
	if _, err := admitOnce(testLimits, extra); err == nil {
		t.Error("a buffer the request does not use was admitted")
	}
	oversized := fixture(t, "text")
	oversized[0] = framePart{append(oversized[0][0], make([]byte, maxRequestMessageBytes)...)}
	if _, err := admitOnce(testLimits, oversized); err == nil {
		t.Error("an oversized request message was admitted")
	}
	short := testLimits
	short.maxModelLen = 100
	if _, err := admitOnce(short, fixture(t, "long")); err == nil {
		t.Error("a prompt longer than the model allows was admitted")
	}
}

func TestSharedStateFieldsAreOverwritten(t *testing.T) {
	parts := altered(t, "text", func(request *packValue) {
		request.items[fieldClientIndex] = packInteger(7)
		request.items[fieldCurrentWave] = packInteger(9)
		request.items[fieldArrivalTime] = packValue{kind: packFloat, float: 0}
		request.items[fieldPriority] = packInteger(math.MinInt64)
		request.items[fieldCacheSalt] = packText("another-callers-salt")
	})
	forwarded, err := admitOnce(testLimits, parts)
	if err != nil {
		t.Fatal(err)
	}
	request, _ := decodePack(forwarded[0][0])
	if request.items[fieldClientIndex].integer != 0 || request.items[fieldCurrentWave].integer != 0 ||
		request.items[fieldArrivalTime].float != testArrival {
		t.Errorf("shared fields were forwarded as sent: %+v", request.items[fieldArrivalTime:fieldPriority])
	}
	if request.items[fieldPriority].integer != 0 || !request.items[fieldCacheSalt].isNil() {
		t.Error("a connection without a token chose its own priority or cache salt")
	}

	// A bound request gets its own priority and salt, whatever the worker wrote.
	bound := newWorkerRequests()
	bound.bound, bound.asked = true, admission{priority: 3, cacheSalt: "the-callers-salt"}
	forwarded, err = testLimits.admitRequest(parts, testArrival, bound)
	if err != nil {
		t.Fatal(err)
	}
	request, _ = decodePack(forwarded[0][0])
	if request.items[fieldPriority].integer != 3 || request.items[fieldCacheSalt].text() != "the-callers-salt" {
		t.Error("the engine request did not get what the caller's request asked for")
	}
}

func TestAborts(t *testing.T) {
	names := appendPack(nil, packList(packText("chatcmpl-1"), packText("0_chatcmpl-1")))
	forwarded, err := admitAbort(wholeParts(names))
	if err != nil {
		t.Errorf("a list of request ids was refused: %v", err)
	}
	// What goes on is the gate's own encoding, without a sender's padding.
	padded := append([]byte{0xdc, 0x00, 0x02}, names[1:]...)
	again, err := admitAbort(wholeParts(padded))
	if err != nil || !bytes.Equal(again[0][0], forwarded[0][0]) || bytes.Equal(again[0][0], padded) {
		t.Errorf("an abort was forwarded as it was sent (%v)", err)
	}
	for name, parts := range map[string][]framePart{
		"no part":    nil,
		"not a list": wholeParts(appendPack(nil, packText("chatcmpl-1"))),
		"two parts":  wholeParts(names, names),
	} {
		if _, err := admitAbort(parts); err == nil {
			t.Errorf("an abort with %s was admitted", name)
		}
	}
}

// knownFields reads the field lists the image build checks against vLLM.
func knownFields(t *testing.T) map[string][]string {
	t.Helper()
	content, err := os.ReadFile(filepath.Join("policy", "handoff_fields.txt"))
	if err != nil {
		t.Fatal(err)
	}
	fields := map[string][]string{}
	for _, line := range strings.Split(string(content), "\n") {
		if words := strings.Fields(line); len(words) > 1 && !strings.HasPrefix(line, "#") {
			fields[words[0]] = words[1:]
		}
	}
	return fields
}

func TestEveryKnownFieldHasARule(t *testing.T) {
	fields := knownFields(t)
	keys := func(rules map[string]fieldCheck) []string {
		names := make([]string, 0, len(rules))
		for name := range rules {
			names = append(names, name)
		}
		return names
	}
	sameSet := func(structure string, ruled []string) {
		t.Helper()
		known := slices.Clone(fields[structure])
		slices.Sort(known)
		slices.Sort(ruled)
		if !slices.Equal(known, ruled) {
			t.Errorf("%s: vLLM has %v, the gate rules %v", structure, known, ruled)
		}
	}
	sameSet("SamplingParams", keys(samplingFields))
	sameSet("StructuredOutputsParams", keys(structuredOutputFields))
	if len(fields["EngineCoreRequest"]) != requestFieldCount {
		t.Errorf("the gate knows %d engine request fields, vLLM has %d", requestFieldCount, len(fields["EngineCoreRequest"]))
	}
	positions := map[string]int{
		"request_id": fieldRequestID, "prompt_token_ids": fieldPromptTokenIDs, "mm_features": fieldFeatures,
		"sampling_params": fieldSamplingParams, "pooling_params": fieldPoolingParams, "arrival_time": fieldArrivalTime,
		"lora_request": fieldLoraRequest, "cache_salt": fieldCacheSalt, "data_parallel_rank": fieldDataParallelRank,
		"prompt_embeds": fieldPromptEmbeds, "prompt_is_token_ids": fieldPromptIsTokenIDs, "client_index": fieldClientIndex,
		"current_wave": fieldCurrentWave, "priority": fieldPriority, "trace_headers": fieldTraceHeaders,
		"resumable": fieldResumable, "external_req_id": fieldExternalRequestID, "reasoning_ended": fieldReasoningEnded,
		"reasoning_parser_kwargs": fieldReasoningParserArguments, "abort_immediately": fieldAbortImmediately,
		"session_id": fieldSessionID, "kv_hints": fieldKVHints, "block_hashes": fieldBlockHashes,
	}
	for position, name := range fields["EngineCoreRequest"] {
		if known, ok := positions[name]; !ok || known != position {
			t.Errorf("engine request field %q is at position %d in vLLM", name, position)
		}
	}
	poolingPositions := map[string]int{
		"use_activation": poolingUseActivation, "dimensions": poolingDimensions, "step_tag_id": poolingStepTagID,
		"returned_token_ids": poolingReturnedTokenIDs, "task": poolingTask, "requires_token_ids": poolingRequiresTokenIDs,
		"skip_reading_prefix_cache": poolingSkipReadingPrefixCache, "late_interaction_params": poolingLateInteraction,
		"extra_kwargs": poolingExtraArguments, "output_kind": poolingOutputKind, "late_chunking_params": poolingLateChunking,
	}
	if len(fields["PoolingParams"]) != poolingFieldCount {
		t.Errorf("the gate knows %d pooling fields, vLLM has %d", poolingFieldCount, len(fields["PoolingParams"]))
	}
	for position, name := range fields["PoolingParams"] {
		if known, ok := poolingPositions[name]; !ok || known != position {
			t.Errorf("pooling field %q is at position %d in vLLM", name, position)
		}
	}
	if !slices.Equal(fields["MultiModalFeatureSpec"], featureFields) || !slices.Equal(fields["PlaceholderRange"], positionFields) {
		t.Error("the multimodal item fields differ from vLLM's")
	}
	repetition := []string{"max_pattern_size", "min_pattern_size", "min_count"}
	if !slices.Equal(fields["RepetitionDetectionParams"], repetition) {
		t.Error("the repetition detection fields differ from vLLM's")
	}
}

func TestLargeTensorsAreDigestedInBlocks(t *testing.T) {
	// A tensor of two chunks and a bit, in the image fixture's pixel slot.
	const elements = (2*frameChunkBytes + 2*digestBlockBytes + 6) / 2
	build := func() []framePart {
		parts := altered(t, "image", func(request *packValue) {
			entry(featureField(request, "pixel_values"), "data").items[1] = packList(packInteger(elements))
			setKey(&entry(featureField(request, "pixel_values"), "field").items[1], "slices",
				packList(packList(packList(packInteger(0), packInteger(elements), packValue{}))))
		})
		var received bytes.Buffer
		if err := writeFrame(&received, frameAdd, wholeParts(make([]byte, 2*elements))); err != nil {
			t.Fatal(err)
		}
		large, _, err := readFrame(&received, newMemoryBudget(gateMemoryBytes), nil)
		if err != nil {
			t.Fatal(err)
		}
		parts[1] = large.parts[0]
		return parts
	}
	identifier := func(parts []framePart) string {
		t.Helper()
		forwarded, err := admitOnce(testLimits, parts)
		if err != nil {
			t.Fatal(err)
		}
		request, _ := decodePack(forwarded[0][0])
		return entry(firstFeature(&request), "identifier").text()
	}
	original := identifier(build())
	if identifier(build()) != original {
		t.Error("the same tensor got two identifiers")
	}
	for _, chunk := range []int{0, 1, 2} {
		changed := build()
		changed[1][chunk][len(changed[1][chunk])-1] ^= 0x01
		if identifier(changed) == original {
			t.Errorf("a change in chunk %d kept the identifier", chunk)
		}
	}
}

func TestListsAtTheEngineLimitsAreAdmitted(t *testing.T) {
	change := func(name string, value packValue) func(*packValue) {
		return func(request *packValue) { setKey(&request.items[fieldSamplingParams], name, value) }
	}
	for name, alter := range map[string]func(*packValue){
		"biased tokens":    change("logit_bias", packIndexed(engineBiasedTokens)),
		"allowed tokens":   change("allowed_token_ids", packCounted(engineAllowedTokens)),
		"stop tokens":      change("_all_stop_token_ids", packCounted(engineStopTokens)),
		"score formatting": change("_detokenize_logprobs", packTrue()),
		"scored tokens":    change("logprob_token_ids", packCounted(engineScoredTokens)),
		"banned sequences": change("_bad_words_token_ids", packRepeated(int(testLimits.maxBannedSequences), packList(packInteger(1)))),
		"largest seed":     change("seed", packInteger(math.MaxInt64)),
		"last logit":       change("_all_stop_token_ids", packList(packInteger(testLimits.vocabularySize-1))),
	} {
		if _, err := admitOnce(testLimits, altered(t, "text", alter)); err != nil {
			t.Errorf("%s at the limit were refused: %v", name, err)
		}
	}
}

func TestPatternConstraintsFollowTheServersSwitch(t *testing.T) {
	withoutRegex := testLimits
	withoutRegex.regexConstraints = false
	regex := altered(t, "schema", func(request *packValue) {
		constraints := entry(&request.items[fieldSamplingParams], "structured_outputs")
		setKey(constraints, "json", packValue{})
		setKey(constraints, "regex", packText("[a-z]+"))
	})
	if _, err := admitOnce(testLimits, regex); err != nil {
		t.Errorf("a regular expression constraint was refused: %v", err)
	}
	if _, err := admitOnce(withoutRegex, regex); err == nil {
		t.Error("a regular expression constraint was admitted on a server that switches them off")
	}
}

func TestSessionsAndRepeatedRequestIDs(t *testing.T) {
	// The turns of a session arrive under one id.
	session := newWorkerRequests()
	session.bound = true
	for turn := range 3 {
		if _, err := testLimits.admitRequest(fixture(t, "text"), testArrival, session); err != nil {
			t.Fatalf("turn %d of a session was refused: %v", turn, err)
		}
	}

	// A model that only pools takes more requests of one connection.
	pooling := testLimits
	pooling.generates = false
	for _, engine := range []struct {
		limits  handoffLimits
		fixture string
		most    int
	}{
		{testLimits, "text", maxConnectionRequests},
		{testLimits, "pooling", maxConnectionRequests},
		{pooling, "pooling", maxPoolingRequests},
	} {
		crowded := newWorkerRequests()
		crowded.bound = true
		for index := range engine.most + 1 {
			parts := altered(t, engine.fixture, func(request *packValue) {
				request.items[fieldRequestID] = packText("request-" + strconv.Itoa(index))
			})
			_, err := engine.limits.admitRequest(parts, testArrival, crowded)
			if refused := index == engine.most; refused != (err != nil) {
				t.Fatalf("request %d of %d on one connection: %v", index, engine.most, err)
			}
		}
	}
}

func TestIdentifierCoversWhereTheItemGoes(t *testing.T) {
	identifier := func(parts []framePart) string {
		t.Helper()
		forwarded, err := admitOnce(testLimits, parts)
		if err != nil {
			t.Fatal(err)
		}
		request, _ := decodePack(forwarded[0][0])
		return entry(firstFeature(&request), "identifier").text()
	}
	original := identifier(fixture(t, "image"))
	moved := identifier(altered(t, "image", func(request *packValue) {
		setKey(entry(firstFeature(request), "mm_position"), "offset", packInteger(3))
	}))
	if moved != original {
		t.Error("the same item at another offset got another identifier")
	}
	otherMask := altered(t, "image", func(request *packValue) {
		// Swap which of the first two positions takes an embedding.
		mask := entry(entry(firstFeature(request), "mm_position"), "is_embed").items[2].bytes
		mask[0], mask[1] = mask[1], mask[0]
	})
	if identifier(otherMask) == original {
		t.Error("another placeholder mask kept the identifier")
	}
	unmasked := altered(t, "image", func(request *packValue) {
		setKey(entry(firstFeature(request), "mm_position"), "is_embed", packValue{})
	})
	if identifier(unmasked) == original {
		t.Error("an item without its mask kept the identifier")
	}
}

// FuzzAdmitRequest checks that the rules return and admit their output again.
func FuzzAdmitRequest(f *testing.F) {
	for _, name := range []string{"text", "long", "schema", "image", "pooling"} {
		parts := fixtureFile(f, name)
		buffers := [][]byte{nil, nil, nil}
		for index, part := range parts[1:] {
			if index < len(buffers) {
				buffers[index] = part[0]
			}
		}
		f.Add(parts[0][0], buffers[0], buffers[1], buffers[2])
	}
	f.Fuzz(func(t *testing.T, message, first, second, third []byte) {
		parts := wholeParts(message)
		for _, buffer := range [][]byte{first, second, third} {
			if buffer != nil {
				parts = append(parts, framePart{buffer})
			}
		}
		forwarded, err := admitOnce(testLimits, parts)
		if err != nil {
			return
		}
		again, err := admitOnce(testLimits, forwarded)
		if err != nil {
			t.Fatalf("the gate refused what it had admitted: %v", err)
		}
		if !bytes.Equal(again[0][0], forwarded[0][0]) {
			t.Fatal("admitting a request twice changed it")
		}
	})
}

func TestTheGateUsesTheSamplerLimitsTheBuildChecks(t *testing.T) {
	content, err := os.ReadFile(filepath.Join("policy", "engine_limits.txt"))
	if err != nil {
		t.Fatal(err)
	}
	checked := map[string]int{}
	for _, line := range strings.Split(string(content), "\n") {
		if words := strings.Fields(line); len(words) == 2 && !strings.HasPrefix(line, "#") {
			checked[words[0]], _ = strconv.Atoi(words[1])
		}
	}
	used := map[string]int{
		"allowed_token_ids": engineAllowedTokens,
		"logit_bias":        engineBiasedTokens,
		"stop_token_ids":    engineStopTokens,
		"logprob_token_ids": engineScoredTokens,
	}
	if !maps.Equal(checked, used) {
		t.Errorf("the gate uses %v, the image build checks %v", used, checked)
	}
}

// promptOf replaces a request's prompt with one of count tokens.
func promptOf(count int64) func(*packValue) {
	return func(request *packValue) {
		prompt := &request.items[fieldPromptTokenIDs]
		prompt.items[1] = packList(packInteger(count))
		prompt.items[2].bytes = make([]byte, 4*count)
	}
}

func TestRequestsFollowWhatVLLMsOwnRequestHandlingProduces(t *testing.T) {
	sampling := func(name string, value packValue) func(*packValue) {
		return func(request *packValue) { setKey(&request.items[fieldSamplingParams], name, value) }
	}
	constraint := func(name string, value packValue) func(*packValue) {
		return func(request *packValue) {
			setKey(entry(&request.items[fieldSamplingParams], "structured_outputs"), name, value)
		}
	}
	both := func(changes ...func(*packValue)) func(*packValue) {
		return func(request *packValue) {
			for _, change := range changes {
				change(request)
			}
		}
	}
	repetition := func(longest, shortest, count int64) func(*packValue) {
		return sampling("repetition_detection", packObject(
			packEntry{packText("max_pattern_size"), packInteger(longest)},
			packEntry{packText("min_pattern_size"), packInteger(shortest)},
			packEntry{packText("min_count"), packInteger(count)}))
	}
	withoutRegex := testLimits
	withoutRegex.regexConstraints = false

	for _, test := range []struct {
		name    string
		limits  handoffLimits
		fixture string
		change  func(*packValue)
		// reason is part of why the request is refused; an admitted one has none.
		reason string
	}{
		{"stop tokens inside the full list", testLimits, "text", both(
			sampling("stop_token_ids", packCounted(engineStopTokens-1)),
			sampling("_all_stop_token_ids", packCounted(engineStopTokens))), ""},
		{"a stop token the full list lacks", testLimits, "text", both(
			sampling("stop_token_ids", packList(packInteger(5))),
			sampling("_all_stop_token_ids", packList(packInteger(6)))), `"stop_token_ids" must be among`},
		{"stop tokens with no full list", testLimits, "text", sampling("stop_token_ids", packList(packInteger(5))), `"stop_token_ids" must be among`},
		{"stop tokens beyond a full list that is full", testLimits, "text", both(
			sampling("stop_token_ids", packList(packInteger(engineStopTokens))),
			sampling("_all_stop_token_ids", packCounted(engineStopTokens))), `"stop_token_ids" must be among`},
		{"a stop token set as large as the engine takes", testLimits, "text", both(both(
			sampling("stop_token_ids", packCounted(engineStopTokens)),
			sampling("_all_stop_token_ids", packCounted(engineStopTokens))),
			sampling("_stop_token_ids_set", packCounted(engineStopTokens))), ""},
		{"a stop token set from before the model's own were added", testLimits, "text", both(both(
			sampling("stop_token_ids", packCounted(3)),
			sampling("_all_stop_token_ids", packCounted(4))),
			sampling("_stop_token_ids_set", packList(packInteger(1)))), ""},
		{"a stop token set with a token the request does not stop on", testLimits, "text", both(both(
			sampling("stop_token_ids", packList(packInteger(5))),
			sampling("_all_stop_token_ids", packList(packInteger(5), packInteger(6)))),
			sampling("_stop_token_ids_set", packList(packInteger(6)))), `"_stop_token_ids_set" must be among`},
		{"a stop token set of a request with no stop tokens", testLimits, "text",
			sampling("_stop_token_ids_set", packList(packInteger(5))), `"_stop_token_ids_set" must be among`},

		{"the longest prompt that leaves room for output", testLimits, "text", promptOf(testLimits.maxModelLen - 1), ""},
		{"a prompt that leaves no room for output", testLimits, "text", promptOf(testLimits.maxModelLen), "prompt_token_ids must be fewer than"},
		{"a prompt as long as a pooling model takes", testLimits, "pooling", promptOf(testLimits.maxModelLen), ""},

		{"banned sequences of one token", testLimits, "text", sampling("_bad_words_token_ids", packList(packList(packInteger(1)), packList(packInteger(2)))), ""},
		{"an empty banned sequence", testLimits, "text", sampling("_bad_words_token_ids", packList(packList())), "must not have an empty sequence"},
		{"an empty banned sequence among others", testLimits, "text", sampling("_bad_words_token_ids", packList(packList(packInteger(1)), packList())), "must not have an empty sequence"},

		{"repetition detection at its bounds", testLimits, "text", repetition(maxRepetitionPattern, maxRepetitionPattern, maxRepetitionCount), ""},
		{"repetition detection switched off", testLimits, "text", repetition(0, 0, 0), ""},
		{"a longer pattern to detect", testLimits, "text", repetition(maxRepetitionPattern+1, 1, 2), `"max_pattern_size" must be an integer`},
		{"more repeats to detect", testLimits, "text", repetition(8, 1, maxRepetitionCount+1), `"min_count" must be an integer`},
		{"a shortest pattern above the longest", testLimits, "text", repetition(8, 9, 2), `"min_pattern_size" must be at most`},
		{"one repeat to detect", testLimits, "text", repetition(8, 1, 1), `"min_count" must be at least`},

		{"a pattern of white space", testLimits, "schema", constraint("regex", packText("\n\t ")), ""},
		{"a pattern with a NUL", testLimits, "schema", constraint("regex", packText("a\x00b")), "pattern has a control character"},
		{"a pattern with another control character", testLimits, "schema", constraint("regex", packText("a\x1bb")), "pattern has a control character"},
		{"a schema pattern with a NUL", testLimits, "schema", constraint("json", packObject(packEntry{packText("pattern"), packText("a\x00b")})), "pattern has a control character"},
		{"a schema pattern with a NUL, as text", testLimits, "schema", constraint("json", packText(`{"pattern":"a\u0000b"}`)), "pattern has a control character"},
		{"a white space pattern with a NUL", testLimits, "schema", constraint("whitespace_pattern", packText("\x00")), "pattern has a control character"},
		{"a white space pattern", testLimits, "schema", constraint("whitespace_pattern", packText("[ \n]*")), ""},
		{"a white space pattern where patterns are off", withoutRegex, "schema", constraint("whitespace_pattern", packText("[ \n]*")), "is switched off"},
		{"a blank grammar", testLimits, "schema", constraint("grammar", packText(" \n")), "must not be blank"},
		{"a grammar at its nesting bound", testLimits, "schema", constraint("grammar", packText("root ::= "+strings.Repeat("(", maxGrammarNesting)+`"a"`+strings.Repeat(")", maxGrammarNesting))), ""},
		{"a grammar past its nesting bound", testLimits, "schema", constraint("grammar", packText("root ::= "+strings.Repeat("(", maxGrammarNesting+1)+`"a"`+strings.Repeat(")", maxGrammarNesting+1))), "pattern nests deeper"},
		{"nothing to choose from", testLimits, "schema", constraint("choice", packList()), "must not be empty"},

		{"scored tokens and their number", testLimits, "text", both(
			sampling("logprob_token_ids", packCounted(3)), sampling("logprobs", packInteger(3))), ""},
		{"scored tokens without a number", testLimits, "text", sampling("logprob_token_ids", packCounted(3)), ""},
		{"scored tokens and another number", testLimits, "text", both(
			sampling("logprob_token_ids", packCounted(3)), sampling("logprobs", packInteger(5))), `"logprobs" must be the length`},

		{"biased tokens", testLimits, "text", sampling("logit_bias", packIndexed(1)), ""},
	} {
		_, err := admitOnce(test.limits, altered(t, test.fixture, test.change))
		switch {
		case test.reason == "" && err != nil:
			t.Errorf("%s was refused: %v", test.name, err)
		case test.reason != "" && err == nil:
			t.Errorf("%s was admitted", test.name)
		case test.reason != "" && !strings.Contains(err.Error(), test.reason):
			t.Errorf("%s was refused for another reason: %v", test.name, err)
		}
	}
}

func TestAConnectionShowsItsTokenBeforeItAdds(t *testing.T) {
	// testLimits serves realtime sessions too: no engine takes a request with no token.
	if _, err := testLimits.admitRequest(fixture(t, "text"), testArrival, newWorkerRequests()); err == nil ||
		!strings.Contains(err.Error(), "no token") {
		t.Errorf("a request on a connection that showed no token: %v", err)
	}
	if _, err := admitOnce(testLimits, fixture(t, "text")); err != nil {
		t.Errorf("a request on a connection that showed its token was refused: %v", err)
	}
	// A request is checked before its token is asked for.
	broken := altered(t, "text", promptOf(testLimits.maxModelLen+1))
	if _, err := testLimits.admitRequest(broken, testArrival, newWorkerRequests()); err == nil ||
		strings.Contains(err.Error(), "no token") {
		t.Errorf("a request that breaks a rule, with no token: %v", err)
	}
}

// inlineTensor is a tensor of one dimension whose bytes travel in the message.
func inlineTensor(elementType string, raw ...byte) packValue {
	count := int64(len(raw) / tensorElementBytes[elementType])
	return packList(packText(elementType), packList(packInteger(count)), packValue{kind: packExtension, extension: rawViewExtension, bytes: raw})
}

func TestAConnectionAddsNoMoreThanOneFrameMayCarry(t *testing.T) {
	named := func(id string) []framePart {
		return altered(t, "long", func(request *packValue) { request.items[fieldRequestID] = packText(id) })
	}
	var size int64
	for _, part := range named("a") {
		size += part.size()
	}
	worker := newWorkerRequests()
	worker.bound = true
	// Room for one more request of this size, and not for two.
	worker.added = maxFrameBytes - 2*size + 1
	if _, err := testLimits.admitRequest(named("a"), testArrival, worker); err != nil {
		t.Fatalf("a request that fits what the connection may add was refused: %v", err)
	}
	if _, err := testLimits.admitRequest(named("b"), testArrival, worker); err == nil || !strings.Contains(err.Error(), "bytes in all") {
		t.Errorf("a request beyond what the connection may add: %v", err)
	}
}

func TestTheScoresOfAPromptMustFitOneAnswer(t *testing.T) {
	scored := func(request *packValue) {
		setKey(&request.items[fieldSamplingParams], "prompt_logprobs", packInteger(1))
	}
	prompt, _ := admittedPrompt(t, altered(t, "text", scored))
	// Two scored tokens and a rank for every position of the prompt.
	needed := prompt * (2*testLimits.scoredEntry + testLimits.scoredPosition)
	fits, short := testLimits, testLimits
	fits.outputCap, short.outputCap = needed, needed-1
	if _, err := admitOnce(fits, altered(t, "text", scored)); err != nil {
		t.Errorf("scores that fit one answer were refused: %v", err)
	}
	if _, err := admitOnce(short, altered(t, "text", scored)); err == nil || !strings.Contains(err.Error(), "prompt_logprobs") {
		t.Errorf("scores that do not fit one answer: %v", err)
	}
	if _, err := admitOnce(short, fixture(t, "text")); err != nil {
		t.Errorf("a request that asks for no scores of its prompt was refused: %v", err)
	}
	// So many scored tokens that their size, multiplied out, overflows.
	many := func(request *packValue) {
		setKey(&request.items[fieldSamplingParams], "prompt_logprobs", packInteger(1<<61-1))
	}
	if _, err := admitOnce(fits, altered(t, "text", many)); err == nil || !strings.Contains(err.Error(), "prompt_logprobs") {
		t.Errorf("scored tokens whose size wraps around: %v", err)
	}
}

// admittedPrompt returns the number of tokens in a request's prompt.
func admittedPrompt(t *testing.T, parts []framePart) (int64, error) {
	t.Helper()
	request, err := decodePack(parts[0][0])
	if err != nil {
		t.Fatal(err)
	}
	return request.items[fieldPromptTokenIDs].items[1].items[0].integer, nil
}
