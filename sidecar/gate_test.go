package main

import (
	"bytes"
	"encoding/binary"
	"errors"
	"io"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"slices"
	"testing"
	"time"
)

func TestFramesRoundTrip(t *testing.T) {
	var wire bytes.Buffer
	parts := [][]byte{{1, 2, 3}, {}, bytes.Repeat([]byte{9}, 70000)}
	if err := writeFrame(&wire, frameAdd, wholeParts(parts...)); err != nil {
		t.Fatal(err)
	}
	budget := newMemoryBudget(gateMemoryBytes)
	received, held, err := readFrame(&wire, budget, nil)
	if err != nil {
		t.Fatal(err)
	}
	if held.bytes != 70003 || budget.available != gateMemoryBytes-held.bytes {
		t.Errorf("the frame holds %d bytes of the budget", held.bytes)
	}
	if received.kind != frameAdd || len(received.parts) != len(parts) {
		t.Fatalf("unexpected frame %d with %d parts", received.kind, len(received.parts))
	}
	for index, part := range parts {
		if got, _ := received.parts[index].whole(); !bytes.Equal(got, part) {
			t.Errorf("part %d changed", index)
		}
	}
}

func TestLargePartsArriveInChunks(t *testing.T) {
	var wire bytes.Buffer
	large := bytes.Repeat([]byte{7}, frameChunkBytes+5)
	if err := writeFrame(&wire, frameAdd, wholeParts(large)); err != nil {
		t.Fatal(err)
	}
	received, _, err := readFrame(&wire, newMemoryBudget(gateMemoryBytes), nil)
	if err != nil {
		t.Fatal(err)
	}
	part := received.parts[0]
	if len(part) != 2 || len(part[0]) != frameChunkBytes || len(part[1]) != 5 || part.size() != int64(len(large)) {
		t.Fatalf("the part arrived as %d chunks of %d bytes in all", len(part), part.size())
	}
	if _, contiguous := part.whole(); contiguous {
		t.Error("a part of two chunks was reported as one slice")
	}
	var forwarded bytes.Buffer
	if err := writeFrame(&forwarded, frameAdd, received.parts); err != nil {
		t.Fatal(err)
	}
	if !bytes.HasSuffix(forwarded.Bytes(), large) {
		t.Error("the chunks were not forwarded as the bytes that arrived")
	}
}

func TestOversizedFramesAreRefused(t *testing.T) {
	head := func(parts uint32, sizes ...uint64) *bytes.Buffer {
		encoded := make([]byte, frameHeadBytes)
		encoded[0] = frameAdd
		binary.LittleEndian.PutUint32(encoded[4:], parts)
		for _, size := range sizes {
			encoded = binary.LittleEndian.AppendUint64(encoded, size)
		}
		return bytes.NewBuffer(encoded)
	}
	budget := newMemoryBudget(gateMemoryBytes)
	if _, _, err := readFrame(head(maxFrameParts+1), budget, nil); err == nil {
		t.Error("a frame with too many parts was read")
	}
	if _, _, err := readFrame(head(1, maxFrameBytes+1), budget, nil); err == nil {
		t.Error("a frame with an oversized part was read")
	}
	if _, _, err := readFrame(head(2, maxFrameBytes, 1), budget, nil); err == nil {
		t.Error("a frame whose parts add up to too much was read")
	}
}

func TestADeclaredLengthTakesItsPlaceAndNoMemory(t *testing.T) {
	// The frame declares a large part and delivers two bytes of it.
	encoded := make([]byte, frameHeadBytes)
	encoded[0] = frameAdd
	binary.LittleEndian.PutUint32(encoded[4:], 1)
	encoded = binary.LittleEndian.AppendUint64(encoded, maxFrameBytes)
	encoded = append(encoded, 1, 2)
	budget := newMemoryBudget(gateMemoryBytes)
	var before, after runtime.MemStats
	runtime.ReadMemStats(&before)
	_, held, err := readFrame(bytes.NewReader(encoded), budget, nil)
	runtime.ReadMemStats(&after)
	if err == nil {
		t.Fatal("a truncated frame was read")
	}
	if held.bytes != maxFrameBytes || budget.available != gateMemoryBytes-held.bytes {
		t.Errorf("a frame that declared %d bytes holds %d of the budget", maxFrameBytes, held.bytes)
	}
	if allocated := after.TotalAlloc - before.TotalAlloc; allocated > 2*frameChunkBytes {
		t.Errorf("a frame that delivered two bytes took %d bytes of memory", allocated)
	}
}

func TestTheMemoryBudgetMakesFramesWait(t *testing.T) {
	budget := newMemoryBudget(10)
	budget.take(8)
	granted := make(chan bool)
	go func() {
		_, got := budget.take(5)
		granted <- got
	}()
	select {
	case <-granted:
		t.Fatal("more than the budget was taken")
	case <-time.After(50 * time.Millisecond):
	}
	budget.give(8)
	select {
	case got := <-granted:
		if !got {
			t.Error("the waiting frame gave up although its memory came")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the waiting frame never got its memory")
	}
}

func TestAFrameWaitsForMemoryOnlySoLong(t *testing.T) {
	if 4*maxFrameBytes > gateMemoryBytes {
		t.Errorf("one frame may take %d of the %d bytes all frames share", maxFrameBytes, gateMemoryBytes)
	}
	budget := newMemoryBudget(10)
	if budget.patience != deadlineFor(maxFrameBytes) {
		t.Errorf("a frame waits %v for memory; the largest frame may take %v to arrive", budget.patience, deadlineFor(maxFrameBytes))
	}
	// A frame that delivers nothing has no longer than one of no length.
	if deadlineFor(0) != frameDeadline || deadlineFor(frameChunkBytes) != frameDeadline+chunkTime {
		t.Errorf("a frame has %v to start and %v once a chunk is there", deadlineFor(0), deadlineFor(frameChunkBytes))
	}
	budget.patience = 50 * time.Millisecond
	budget.take(8)
	var wire bytes.Buffer
	if err := writeFrame(&wire, frameAdd, wholeParts(make([]byte, 5))); err != nil {
		t.Fatal(err)
	}
	_, held, err := readFrame(&wire, budget, nil)
	if !errors.Is(err, errGateFull) || held.bytes != 0 || budget.available != 2 {
		t.Errorf("a frame with no memory to be had: %v, holding %d, with %d left", err, held.bytes, budget.available)
	}
}

func TestAFramesClockFollowsWhatHasArrived(t *testing.T) {
	var wire bytes.Buffer
	if err := writeFrame(&wire, frameAdd, wholeParts(make([]byte, frameChunkBytes+5), make([]byte, 3))); err != nil {
		t.Fatal(err)
	}
	var seen []int64
	if _, _, err := readFrame(&wire, newMemoryBudget(gateMemoryBytes), func(arrived int64) { seen = append(seen, arrived) }); err != nil {
		t.Fatal(err)
	}
	// The head, then each piece with what was there before it.
	if want := []int64{0, 0, frameChunkBytes, frameChunkBytes + 5}; !slices.Equal(seen, want) {
		t.Errorf("the clock was set with %v bytes arrived, not %v", seen, want)
	}
}

func TestSmallFramesDoNotWaitForLargeOnes(t *testing.T) {
	budget := newGateMemory()
	budget.patience = 50 * time.Millisecond
	large, room := budget.take(gateMemoryBytes - gateTextBytes)
	if !room {
		t.Fatal("the large frames' share could not be taken")
	}
	if _, room := budget.take(textFrameBytes + 1); room {
		t.Error("a frame larger than a message was given memory kept for small ones")
	}
	small, room := budget.take(textFrameBytes)
	if !room || !small.small {
		t.Fatal("a frame the size of a message waited for a large one")
	}
	// A small frame that finds both shares taken gets the next room in either.
	var rest []taken
	for budget.small >= textFrameBytes {
		more, _ := budget.take(textFrameBytes)
		rest = append(rest, more)
	}
	budget.patience = 5 * time.Second
	waited := make(chan taken)
	go func() {
		got, _ := budget.take(textFrameBytes)
		waited <- got
	}()
	select {
	case <-waited:
		t.Fatal("a small frame was given memory that was not there")
	case <-time.After(50 * time.Millisecond):
	}
	small.release()
	select {
	case got := <-waited:
		if !got.small {
			t.Error("the waiting small frame did not get the room a small frame gave back")
		}
		got.release()
	case <-time.After(time.Second):
		t.Fatal("a small frame went on waiting after another gave its room back")
	}
	for _, more := range rest {
		more.release()
	}
	large.release()
	if budget.small != gateTextBytes || budget.available != gateMemoryBytes-gateTextBytes {
		t.Errorf("after everything was released the budget has %d and %d", budget.small, budget.available)
	}
	if 4*maxFrameBytes > gateMemoryBytes || maxFrameBytes > gateMemoryBytes-gateTextBytes {
		t.Error("the largest frame does not fit the share for large frames")
	}
}

// Two frames that each fit the budget and together do not.
func TestFramesThatWaitForMemoryHoldNone(t *testing.T) {
	const part = 40
	budget := newMemoryBudget(2*part + part/2)
	var encoded bytes.Buffer
	if err := writeFrame(&encoded, frameAdd, wholeParts(make([]byte, part), make([]byte, part))); err != nil {
		t.Fatal(err)
	}
	type outcome struct {
		held taken
		err  error
	}
	read := make(chan outcome, 2)
	deliver := make(chan struct{})
	for range 2 {
		reader, writer := io.Pipe()
		go func() {
			_, held, err := readFrame(reader, budget, nil)
			read <- outcome{held, err}
		}()
		go func() {
			// The head and the first part, then the second part.
			_, _ = writer.Write(encoded.Bytes()[:encoded.Len()-part])
			<-deliver
			_, _ = writer.Write(encoded.Bytes()[encoded.Len()-part:])
		}()
	}
	// Both frames have started once one of them has its place.
	for started := time.Now(); available(budget) != part/2; time.Sleep(time.Millisecond) {
		if time.Since(started) > 5*time.Second {
			t.Fatal("neither frame took its place in the budget")
		}
	}
	close(deliver)
	for range 2 {
		select {
		case frame := <-read:
			if frame.err != nil || frame.held.bytes != 2*part {
				t.Fatalf("a frame was read with %v, holding %d", frame.err, frame.held.bytes)
			}
			frame.held.release()
		case <-time.After(5 * time.Second):
			t.Fatal("the frames wait for each other")
		}
	}
}

// testGreeting is what an engine that matches testLimits reports.
func testGreeting() packValue {
	return packObject(
		packEntry{packText("max_model_len"), packInteger(testLimits.maxModelLen)},
		packEntry{packText("max_token_id"), packInteger(testLimits.maxTokenID)},
		packEntry{packText("vocabulary_size"), packInteger(testLimits.vocabularySize)},
		packEntry{packText("max_banned_sequences"), packInteger(testLimits.maxBannedSequences)},
		packEntry{packText("max_banned_tokens"), packInteger(testLimits.maxBannedTokens)},
		packEntry{packText("supported_tasks"), packList(packText("generate"), packText("realtime"), packText("classify"), packText("render"))},
		packEntry{packText("regex_constraints"), packTrue()},
		packEntry{packText("output_cap_bytes"), packInteger(testLimits.outputCap)},
		packEntry{packText("scored_entry_bytes"), packInteger(testLimits.scoredEntry)},
		packEntry{packText("scored_position_bytes"), packInteger(testLimits.scoredPosition)},
	)
}

func TestTheGreetingMustBeComplete(t *testing.T) {
	complete := testGreeting()
	if _, err := readLimits(complete); err != nil {
		t.Fatal(err)
	}
	for index, removed := range complete.entries {
		partial := packObject(slices.Concat(complete.entries[:index], complete.entries[index+1:])...)
		if _, err := readLimits(partial); err == nil {
			t.Errorf("a greeting without %s was accepted", removed.key.text())
		}
	}
}

func TestOnlyAModelThatDoesNotGenerateTakesMoreRequestsOfAConnection(t *testing.T) {
	for _, test := range []struct {
		tasks []string
		most  int
	}{
		{[]string{"embed"}, maxPoolingRequests},
		{[]string{"classify", "token_classify"}, maxPoolingRequests},
		{[]string{"generate"}, maxConnectionRequests},
		{[]string{"transcription"}, maxConnectionRequests},
		{[]string{"embed", "realtime"}, maxConnectionRequests},
	} {
		tasks := make([]packValue, len(test.tasks))
		for index, task := range test.tasks {
			tasks[index] = packText(task)
		}
		greeting := testGreeting()
		setKey(&greeting, "supported_tasks", packList(tasks...))
		limits, err := readLimits(greeting)
		if err != nil || limits.connectionRequests() != test.most {
			t.Errorf("tasks %v: %d requests, %v", test.tasks, limits.connectionRequests(), err)
		}
	}
}

func TestAFaultInTheRulesCostsOneConnection(t *testing.T) {
	address, _ := fakeEngine(t)
	handoffGate := newGate(address, newAdmissions())
	// Limits that make the rules divide by nothing, standing in for a fault.
	handoffGate.limits.Store(nil)
	worker, gateSide := net.Pipe()
	defer worker.Close()
	done := make(chan struct{})
	go func() {
		defer close(done)
		handoffGate.handleWith(gateSide, func(net.Conn, net.Conn, *workerRequests) bool { panic("fault") })
	}()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("the gate did not return from a connection whose rules failed")
	}
	if _, err := worker.Read(make([]byte, 1)); err == nil {
		t.Error("the worker's connection stayed open")
	}
}

// engineHungUp is what the fake engine reports when a worker's connection ends.
const engineHungUp = 0

func fakeEngine(t *testing.T) (string, <-chan frame) {
	t.Helper()
	address := filepath.Join(t.TempDir(), "engine")
	listener, err := net.Listen("unix", address)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { listener.Close() })
	frames := make(chan frame, 16)
	greeting := appendPack(nil, testGreeting())
	go func() {
		for {
			connection, err := listener.Accept()
			if err != nil {
				return
			}
			go func() {
				defer connection.Close()
				greeted := false
				for {
					received, _, err := readFrame(connection, newMemoryBudget(gateMemoryBytes), nil)
					if err != nil {
						// A connection that only asked for the greeting does not report its end.
						if !greeted {
							frames <- frame{kind: engineHungUp}
						}
						return
					}
					if received.kind == frameHello {
						greeted = true
						_ = writeFrame(connection, frameHello, wholeParts(greeting))
						continue
					}
					frames <- received
					_ = writeFrame(connection, frameOutput, wholeParts([]byte{0xc0}))
				}
			}()
		}
	}()
	return address, frames
}

// startGate returns a worker's connection that has shown no token, and the tokens its gate takes.
func startGate(t *testing.T) (net.Conn, <-chan frame, *admissions) {
	t.Helper()
	address, frames := fakeEngine(t)
	issued := newAdmissions()
	handoffGate := newGate(address, issued)
	limits, err := handoffGate.askLimits()
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(limits, testLimits) {
		t.Fatalf("learned limits %+v", limits)
	}
	handoffGate.limits.Store(&limits)
	worker, gateSide := net.Pipe()
	t.Cleanup(func() { worker.Close() })
	go handoffGate.handle(gateSide)
	return worker, frames, issued
}

func TestALargeFrameIsAskedForItsTokenBeforeItIsGivenMemory(t *testing.T) {
	address, _ := fakeEngine(t)
	handoffGate := newGate(address, newAdmissions())
	limits := testLimits
	handoffGate.limits.Store(&limits)
	announce := func(size uint64) error {
		worker, gateSide := net.Pipe()
		defer worker.Close()
		go handoffGate.handle(gateSide)
		head := make([]byte, frameHeadBytes)
		head[0] = frameAdd
		binary.LittleEndian.PutUint32(head[4:], 1)
		// The head and nothing of the part it announces.
		go func() { _, _ = worker.Write(binary.LittleEndian.AppendUint64(head, size)) }()
		_ = worker.SetReadDeadline(time.Now().Add(time.Second))
		_, err := worker.Read(make([]byte, 1))
		return err
	}
	if err := announce(frameChunkBytes + 1); !errors.Is(err, io.EOF) {
		t.Errorf("a large frame on a connection that showed no token was waited for: %v", err)
	}
	if handoffGate.memory.available != gateMemoryBytes-gateTextBytes {
		t.Error("that frame was given memory")
	}
	if err := announce(frameChunkBytes); !errors.Is(err, os.ErrDeadlineExceeded) {
		t.Errorf("a frame of one chunk was not waited for: %v", err)
	}
}

func TestGateForwardsAdmittedRequests(t *testing.T) {
	worker, frames, issued := startGate(t)
	parts := fixture(t, "image")
	token, _ := issued.issue(admission{})
	go func() {
		_ = writeFrame(worker, frameBind, wholeParts([]byte(token)))
		_ = writeFrame(worker, frameAdd, parts)
	}()
	select {
	case forwarded := <-frames:
		message, _ := forwarded.parts[0].whole()
		if forwarded.kind != frameAdd || len(forwarded.parts) != len(parts) || bytes.Equal(message, parts[0][0]) {
			t.Errorf("the engine got frame %d with %d parts", forwarded.kind, len(forwarded.parts))
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the engine got nothing")
	}
	output, _, err := readFrame(worker, newMemoryBudget(gateMemoryBytes), nil)
	if err != nil || output.kind != frameOutput {
		t.Errorf("the worker got %+v (%v)", output, err)
	}
}

func TestGateDropsAWorkerThatBreaksTheRules(t *testing.T) {
	for name, send := range map[string]frame{
		// The engine serves realtime sessions, and those show a token too.
		"a request with no token": {frameAdd, fixture(t, "text")},
		"a refused request": {frameAdd, altered(t, "text", func(request *packValue) {
			request.items[fieldLoraRequest] = packObject()
		})},
		"an output frame":   {frameOutput, wholeParts([]byte{0xc0})},
		"an unknown frame":  {99, nil},
		"a loaded greeting": {frameHello, wholeParts([]byte{0xc0})},
	} {
		worker, frames, _ := startGate(t)
		go func() { _ = writeFrame(worker, send.kind, send.parts) }()
		_ = worker.SetReadDeadline(time.Now().Add(5 * time.Second))
		received, _, err := readFrame(worker, newMemoryBudget(gateMemoryBytes), nil)
		switch {
		case err == nil:
			t.Errorf("after %s the worker still got frame %d", name, received.kind)
		case errors.Is(err, os.ErrDeadlineExceeded):
			t.Errorf("after %s the gate kept the worker's connection open", name)
		}
		// The engine reports a connection over after everything it got on it.
		select {
		case forwarded := <-frames:
			if forwarded.kind != engineHungUp {
				t.Errorf("%s reached the engine as frame %d", name, forwarded.kind)
			}
		case <-time.After(5 * time.Second):
			t.Errorf("after %s the gate kept its connection to the engine open", name)
		}
	}
}

func TestAConnectionGreetsOnce(t *testing.T) {
	worker, _, _ := startGate(t)
	_ = worker.SetReadDeadline(time.Now().Add(5 * time.Second))
	go func() { _ = writeFrame(worker, frameHello, nil) }()
	greeting, _, err := readFrame(worker, newMemoryBudget(gateMemoryBytes), nil)
	if err != nil || greeting.kind != frameHello {
		t.Fatalf("the first greeting was answered with %+v (%v)", greeting, err)
	}
	go func() { _ = writeFrame(worker, frameHello, nil) }()
	if again, _, err := readFrame(worker, newMemoryBudget(gateMemoryBytes), nil); err == nil {
		t.Errorf("a second greeting was answered with frame %d", again.kind)
	} else if errors.Is(err, os.ErrDeadlineExceeded) {
		t.Error("after a second greeting the gate kept the worker's connection open")
	}
}

func TestGateAdmitsNothingBeforeTheEngineIsKnown(t *testing.T) {
	handoffGate := newGate("", newAdmissions())
	if _, err := handoffGate.admit(frame{frameAdd, fixture(t, "text")}, newWorkerRequests()); err == nil {
		t.Error("a request was admitted without limits")
	}
}

func TestATokenBindsAConnectionToItsRequest(t *testing.T) {
	address, frames := fakeEngine(t)
	issued := newAdmissions()
	handoffGate := newGate(address, issued)
	limits := testLimits
	handoffGate.limits.Store(&limits)
	token, _ := issued.issue(admission{priority: 5, cacheSalt: "salt"})

	worker, gateSide := net.Pipe()
	defer worker.Close()
	go handoffGate.handle(gateSide)
	go func() {
		_ = writeFrame(worker, frameBind, wholeParts([]byte(token)))
		_ = writeFrame(worker, frameAdd, fixture(t, "text"))
	}()
	select {
	case forwarded := <-frames:
		message, _ := forwarded.parts[0].whole()
		request, err := decodePack(message)
		if err != nil || forwarded.kind != frameAdd {
			t.Fatalf("the engine got frame %d (%v)", forwarded.kind, err)
		}
		if request.items[fieldPriority].integer != 5 || request.items[fieldCacheSalt].text() != "salt" {
			t.Error("the request did not carry what its token stands for")
		}
	case <-time.After(5 * time.Second):
		t.Fatal("the engine got nothing")
	}
	if _, known := issued.claim(token); known {
		t.Error("a token could be shown twice")
	}
}

func TestOnlyIssuedTokensBind(t *testing.T) {
	issued := newAdmissions()
	handoffGate := newGate("", issued)
	token, _ := issued.issue(admission{priority: 1})
	stranger := newWorkerRequests()
	if handoffGate.bind(wholeParts([]byte("not-a-token")), stranger) == nil {
		t.Error("a token the sidecar never issued was accepted")
	}
	owner := newWorkerRequests()
	if err := handoffGate.bind(wholeParts([]byte(token)), owner); err != nil || owner.asked.priority != 1 {
		t.Errorf("an issued token was refused: %v", err)
	}
	if handoffGate.bind(wholeParts([]byte(token)), owner) == nil {
		t.Error("a connection showed a second token")
	}
	if handoffGate.bind(wholeParts([]byte(token)), newWorkerRequests()) == nil {
		t.Error("a used token was accepted again")
	}
}

func TestWhatARequestAsksFor(t *testing.T) {
	for _, test := range []struct {
		priority []string
		body     string
		want     admission
	}{
		{[]string{"3"}, `{"cache_salt":"s"}`, admission{priority: 3, cacheSalt: "s"}},
		{[]string{" -2 "}, `{}`, admission{priority: -2}},
		{[]string{"5"}, `not json`, admission{priority: 5}},
		{nil, `{"priority":3,"cache_salt":"s"}`, admission{cacheSalt: "s"}},
		{[]string{"1.5"}, `{}`, admission{}},
		{[]string{"high"}, `{}`, admission{}},
		{[]string{"4294967296"}, `{"cache_salt":7}`, admission{}},
		{[]string{"1", "2"}, `{}`, admission{}},
	} {
		header := http.Header{}
		for _, value := range test.priority {
			header.Add(priorityHeader, value)
		}
		if got := admissionOf(header, decode([]byte(test.body))); got != test.want {
			t.Errorf("priority %q with %s asks for %+v", test.priority, test.body, got)
		}
	}
}
