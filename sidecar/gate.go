package main

// The hand-off gate gives each worker's connection its own connection to the
// engine and forwards a worker's frames only if the hand-off rules admit them.

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"log"
	"net"
	"slices"
	"sync"
	"sync/atomic"
	"time"
)

const (
	frameHello  = 1
	frameAdd    = 2
	frameAbort  = 3
	frameOutput = 4
	frameError  = 5
	frameBind   = 6

	// Abstract Unix socket names, shared with vllm/single_use/wire.py.
	gateAddress    = "@tinfoil-single-use-gate"
	engineAddress  = "@tinfoil-single-use-engine"
	workersAddress = "@tinfoil-single-use-workers"

	frameHeadBytes   = 8
	maxFrameParts    = 4096
	maxRefusalBytes  = 200
	helloRetryPeriod = time.Second

	// gateMemoryBytes bounds the frames of all workers together. One frame may
	// take a quarter; gateTextBytes is kept for frames of at most textFrameBytes.
	gateMemoryBytes = 2 << 30
	maxFrameBytes   = gateMemoryBytes / 4
	gateTextBytes   = gateMemoryBytes / 16
	textFrameBytes  = maxRequestMessageBytes
	// A part is held in chunks of this size. It is a multiple of digestBlockBytes
	// and of every tensor element size.
	frameChunkBytes = 16 << 20
	// A worker gets frameDeadline to deliver the head of a frame and as long again
	// for what follows, with chunkTime more for each chunk that has arrived.
	frameDeadline = 10 * time.Second
	chunkTime     = time.Second
	// The pause after an accept error doubles from the first to the second.
	acceptPauseStart = 5 * time.Millisecond
	acceptPauseEnd   = time.Second
)

// deadlineFor is the time a frame has from its start once arrived bytes are in.
func deadlineFor(arrived int64) time.Duration {
	return frameDeadline + time.Duration(arrived/frameChunkBytes)*chunkTime
}

var (
	errGateFull = errors.New("the gate's memory stayed taken")
	errNoToken  = errors.New("the connection has shown no token for its request")
)

// framePart is one part of a frame, in chunks of frameChunkBytes.
type framePart [][]byte

func (p framePart) size() int64 {
	var total int64
	for _, chunk := range p {
		total += int64(len(chunk))
	}
	return total
}

// whole returns the part as one slice, if it has at most one chunk.
func (p framePart) whole() ([]byte, bool) {
	switch len(p) {
	case 0:
		return nil, true
	case 1:
		return p[0], true
	}
	return nil, false
}

func wholeParts(parts ...[]byte) []framePart {
	wrapped := make([]framePart, len(parts))
	for index, part := range parts {
		wrapped[index] = framePart{part}
	}
	return wrapped
}

type frame struct {
	kind  byte
	parts []framePart
}

// memoryBudget bounds the bytes that requests being read or forwarded hold.
type memoryBudget struct {
	mutex     sync.Mutex
	available int64
	// small is kept for what takes at most smallBytes.
	small, smallBytes int64
	// freed is closed, and replaced, each time bytes are given back.
	freed chan struct{}
	// patience is how long a frame waits for bytes that others hold.
	patience time.Duration
}

func newMemoryBudget(bytes int64) *memoryBudget {
	return &memoryBudget{available: bytes, freed: make(chan struct{}), patience: deadlineFor(maxFrameBytes)}
}

// newGateMemory is the budget for the frames of all workers.
func newGateMemory() *memoryBudget {
	budget := newMemoryBudget(gateMemoryBytes - gateTextBytes)
	budget.small, budget.smallBytes = gateTextBytes, textFrameBytes
	return budget
}

// taken is what a frame holds of a budget until it is released.
type taken struct {
	budget *memoryBudget
	bytes  int64
	small  bool
}

func (t taken) release() {
	if t.budget == nil || t.bytes == 0 {
		return
	}
	if !t.small {
		t.budget.give(t.bytes)
		return
	}
	t.budget.mutex.Lock()
	t.budget.small += t.bytes
	t.budget.wake()
	t.budget.mutex.Unlock()
}

// wake lets waiters look again. The caller holds the budget's mutex.
func (b *memoryBudget) wake() {
	close(b.freed)
	b.freed = make(chan struct{})
}

// take takes bytes, waiting up to patience, and reports whether it did.
func (b *memoryBudget) take(bytes int64) (taken, bool) {
	waited := time.NewTimer(b.patience)
	defer waited.Stop()
	for {
		b.mutex.Lock()
		if bytes <= b.smallBytes && bytes <= b.small {
			b.small -= bytes
			b.mutex.Unlock()
			return taken{budget: b, bytes: bytes, small: true}, true
		}
		if b.available >= bytes {
			b.available -= bytes
			b.mutex.Unlock()
			return taken{budget: b, bytes: bytes}, true
		}
		freed := b.freed
		b.mutex.Unlock()
		select {
		case <-freed:
		case <-waited.C:
			return taken{}, false
		}
	}
}

// tryTake takes bytes if they are available, and reports whether it did.
func (b *memoryBudget) tryTake(bytes int64) bool {
	b.mutex.Lock()
	defer b.mutex.Unlock()
	if b.available < bytes {
		return false
	}
	b.available -= bytes
	return true
}

func (b *memoryBudget) give(bytes int64) {
	if bytes == 0 {
		return
	}
	b.mutex.Lock()
	b.available += bytes
	b.wake()
	b.mutex.Unlock()
}

// readFrameHead reads a frame's type and the length of each of its parts.
func readFrameHead(reader io.Reader) (byte, []uint64, error) {
	var head [frameHeadBytes]byte
	if _, err := io.ReadFull(reader, head[:]); err != nil {
		return 0, nil, err
	}
	count := binary.LittleEndian.Uint32(head[4:])
	if count > maxFrameParts {
		return 0, nil, errors.New("frame has too many parts")
	}
	lengths := make([]byte, 8*count)
	if _, err := io.ReadFull(reader, lengths); err != nil {
		return 0, nil, err
	}
	var total uint64
	sizes := make([]uint64, count)
	for index := range sizes {
		sizes[index] = binary.LittleEndian.Uint64(lengths[8*index:])
		if sizes[index] > maxFrameBytes || total+sizes[index] > maxFrameBytes {
			return 0, nil, errors.New("frame is too large")
		}
		total += sizes[index]
	}
	return head[0], sizes, nil
}

// readFrame reads a frame: type byte, part count, part lengths, then the parts.
func readFrame(reader io.Reader, budget *memoryBudget, onTheClock func(arrived int64)) (frame, taken, error) {
	if onTheClock == nil {
		onTheClock = func(int64) {}
	}
	onTheClock(0)
	kind, sizes, err := readFrameHead(reader)
	if err != nil {
		return frame{}, taken{}, err
	}
	parts, held, err := readFrameParts(reader, sizes, budget, onTheClock)
	return frame{kind: kind, parts: parts}, held, err
}

// frameSize is what the parts of a frame take together.
func frameSize(sizes []uint64) int64 {
	var total int64
	for _, size := range sizes {
		total += int64(size)
	}
	return total
}

// readFrameParts takes the parts' size from budget, then reads them with
// onTheClock before each read. The caller releases the result, also on error.
func readFrameParts(reader io.Reader, sizes []uint64, budget *memoryBudget, onTheClock func(arrived int64)) ([]framePart, taken, error) {
	held, room := budget.take(frameSize(sizes))
	if !room {
		return nil, taken{}, errGateFull
	}
	var arrived int64
	parts := make([]framePart, len(sizes))
	for index, size := range sizes {
		for remaining := size; remaining > 0; {
			chunk := min(remaining, frameChunkBytes)
			parts[index] = append(parts[index], make([]byte, chunk))
			onTheClock(arrived)
			if _, err := io.ReadFull(reader, parts[index][len(parts[index])-1]); err != nil {
				return nil, held, err
			}
			remaining -= chunk
			arrived += int64(chunk)
		}
	}
	return parts, held, nil
}

func writeFrame(writer io.Writer, kind byte, parts []framePart) error {
	head := make([]byte, frameHeadBytes, frameHeadBytes+8*len(parts))
	head[0] = kind
	binary.LittleEndian.PutUint32(head[4:], uint32(len(parts)))
	buffers := net.Buffers{nil}
	for _, part := range parts {
		head = binary.LittleEndian.AppendUint64(head, uint64(part.size()))
		buffers = append(buffers, part...)
	}
	buffers[0] = head
	_, err := buffers.WriteTo(writer)
	return err
}

type gate struct {
	engineAddress string
	limits        atomic.Pointer[handoffLimits]
	memory        *memoryBudget
	issued        *admissions
	// logStages makes the gate log how long each engine request took it.
	logStages bool
	// unreachable is set while the engine does not take connections.
	unreachable atomic.Bool
}

func newGate(engineAddress string, issued *admissions) *gate {
	return &gate{engineAddress: engineAddress, memory: newGateMemory(), issued: issued}
}

// learnLimits asks the engine for its limits, retrying until it answers.
func (g *gate) learnLimits() {
	for {
		limits, err := g.askLimits()
		if err == nil {
			g.limits.Store(&limits)
			log.Printf("hand-off gate ready: prompts up to %d tokens, %d logits", limits.maxModelLen, limits.vocabularySize)
			return
		}
		time.Sleep(helloRetryPeriod)
	}
}

func (g *gate) askLimits() (handoffLimits, error) {
	engine, err := net.Dial("unix", g.engineAddress)
	if err != nil {
		return handoffLimits{}, err
	}
	defer engine.Close()
	if err := writeFrame(engine, frameHello, nil); err != nil {
		return handoffLimits{}, err
	}
	answer, held, err := readFrame(engine, g.memory, nil)
	defer held.release()
	if err != nil || answer.kind != frameHello || len(answer.parts) != 1 {
		return handoffLimits{}, errors.New("engine did not answer the greeting")
	}
	greeting, _ := answer.parts[0].whole()
	described, err := decodePack(greeting)
	if err != nil {
		return handoffLimits{}, err
	}
	return readLimits(described)
}

// readLimits reads the engine's greeting, in which every value is required.
func readLimits(described packValue) (handoffLimits, error) {
	var limits handoffLimits
	for name, target := range map[string]*int64{
		"max_model_len":         &limits.maxModelLen,
		"max_token_id":          &limits.maxTokenID,
		"vocabulary_size":       &limits.vocabularySize,
		"max_banned_sequences":  &limits.maxBannedSequences,
		"max_banned_tokens":     &limits.maxBannedTokens,
		"output_cap_bytes":      &limits.outputCap,
		"scored_entry_bytes":    &limits.scoredEntry,
		"scored_position_bytes": &limits.scoredPosition,
	} {
		value, _ := described.lookup(name)
		if value.kind != packInt {
			return handoffLimits{}, fmt.Errorf("engine greeting lacks %s", name)
		}
		*target = value.integer
	}
	if limits.vocabularySize < 1 || limits.maxModelLen < 1 {
		return handoffLimits{}, errors.New("engine greeting reports an empty model")
	}
	if limits.outputCap < 1 || limits.scoredEntry < 1 || limits.scoredPosition < 0 {
		return handoffLimits{}, errors.New("engine greeting reports no room for output")
	}
	tasks, _ := described.lookup("supported_tasks")
	if tasks.kind != packArray {
		return handoffLimits{}, errors.New("engine greeting lacks supported_tasks")
	}
	for _, task := range tasks.items {
		if task.kind != packString {
			return handoffLimits{}, errors.New("engine greeting lists a task that is not a name")
		}
		limits.realtime = limits.realtime || task.text() == realtimeTask
		limits.generates = limits.generates || slices.Contains(generationTasks, task.text())
	}
	regex, _ := described.lookup("regex_constraints")
	if regex.kind != packBool {
		return handoffLimits{}, errors.New("engine greeting lacks regex_constraints")
	}
	limits.regexConstraints = regex.boolean
	return limits, nil
}

// serve accepts workers' connections, pausing after an error that may pass.
func (g *gate) serve(listener net.Listener) {
	pause := time.Duration(0)
	for {
		worker, err := listener.Accept()
		if err != nil {
			var shortage net.Error
			if !errors.As(err, &shortage) || !shortage.Temporary() { //nolint:staticcheck // what net/http asks too
				log.Fatalf("hand-off gate stopped: %v", err)
			}
			pause = min(max(2*pause, acceptPauseStart), acceptPauseEnd)
			log.Printf("hand-off gate: %v; trying again in %v", err, pause)
			time.Sleep(pause)
			continue
		}
		pause = 0
		go g.handle(worker)
	}
}

func (g *gate) handle(worker net.Conn) {
	g.handleWith(worker, g.relay)
}

// handleWith serves one worker's connection, passing each frame to relay.
func (g *gate) handleWith(worker net.Conn, relay func(worker, engine net.Conn, requests *workerRequests) bool) {
	defer worker.Close()
	// A fault in the rules costs that worker its connection and nothing else.
	defer func() {
		if fault := recover(); fault != nil {
			log.Printf("hand-off refused: the rules failed on a frame: %v", fault)
		}
	}()
	engine, err := net.Dial("unix", g.engineAddress)
	if err != nil {
		// Logged once for as long as it lasts.
		if g.unreachable.CompareAndSwap(false, true) {
			log.Printf("hand-off: connections are closed while the engine cannot be reached: %v", err)
		}
		return
	}
	if g.unreachable.CompareAndSwap(true, false) {
		log.Print("hand-off: the engine can be reached")
	}
	defer engine.Close()
	go func() {
		_, _ = io.Copy(worker, engine)
		worker.Close()
	}()
	requests := newWorkerRequests()
	for relay(worker, engine, requests) {
	}
}

// relay forwards one frame if the rules admit it and reports whether to go on.
func (g *gate) relay(worker, engine net.Conn, requests *workerRequests) bool {
	// Only a frame that has started is on the clock.
	var first [1]byte
	if _, err := io.ReadFull(worker, first[:]); err != nil {
		return false
	}
	// The clock starts with the head, and again with the parts.
	var started time.Time
	onTheClock := func(arrived int64) {
		if arrived == 0 {
			started = time.Now()
		}
		_ = worker.SetReadDeadline(started.Add(deadlineFor(arrived)))
	}
	began := time.Now()
	onTheClock(0)
	kind, sizes, err := readFrameHead(io.MultiReader(bytes.NewReader(first[:]), worker))
	if err != nil {
		return false
	}
	// A request larger than a chunk needs its token before it is read.
	if kind == frameAdd && frameSize(sizes) > frameChunkBytes && !requests.bound && g.needsToken() {
		log.Printf("hand-off refused: %v", errNoToken)
		return false
	}
	parts, held, err := readFrameParts(worker, sizes, g.memory, onTheClock)
	defer held.release()
	if err != nil {
		if errors.Is(err, errGateFull) {
			log.Printf("hand-off refused: %v", err)
		}
		return false
	}
	received := frame{kind: kind, parts: parts}
	_ = worker.SetReadDeadline(time.Time{})
	read := time.Now()
	forwarded, err := g.admit(received, requests)
	if err != nil {
		reason := err.Error()
		log.Printf("hand-off refused: %s", reason[:min(len(reason), maxRefusalBytes)])
		return false
	}
	// A token is not forwarded to the engine.
	if received.kind == frameBind {
		return true
	}
	checked := time.Now()
	passedOn := writeFrame(engine, received.kind, forwarded) == nil
	if g.logStages && received.kind == frameAdd {
		log.Printf("stage times: gate id=%s bytes=%d read_ms=%.2f check_ms=%.2f pass_ms=%.2f",
			requests.id, held.bytes, milliseconds(began, read), milliseconds(read, checked), milliseconds(checked, time.Now()))
	}
	return passedOn
}

// needsToken reports whether a connection must show a token to add a request.
func (g *gate) needsToken() bool {
	limits := g.limits.Load()
	return limits == nil || limits.needsToken()
}

// admit returns the parts to forward for a frame a worker sent.
func (g *gate) admit(received frame, requests *workerRequests) ([]framePart, error) {
	switch received.kind {
	case frameHello:
		if len(received.parts) != 0 {
			return nil, refuseHandoff("a greeting carries nothing")
		}
		if requests.greeted {
			return nil, refuseHandoff("a connection greets once")
		}
		requests.greeted = true
		return nil, nil
	case frameAdd:
		limits := g.limits.Load()
		if limits == nil {
			return nil, refuseHandoff("the engine is not ready")
		}
		now := float64(time.Now().UnixNano()) / float64(time.Second)
		return limits.admitRequest(received.parts, now, requests)
	case frameAbort:
		return admitAbort(received.parts)
	case frameBind:
		return nil, g.bind(received.parts, requests)
	}
	return nil, refuseHandoff("frame type %d is not accepted", received.kind)
}

// bind ties a worker's connection to the request whose token it shows.
func (g *gate) bind(parts []framePart, requests *workerRequests) error {
	if len(parts) != 1 || requests.bound {
		return refuseHandoff("a connection shows one token, once")
	}
	token, _ := parts[0].whole()
	asked, known := g.issued.claim(string(token))
	if !known {
		return refuseHandoff("the token is not one the sidecar issued")
	}
	requests.bound, requests.asked = true, asked
	requests.id = stageID(string(token))
	return nil
}
