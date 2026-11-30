package main

import (
	"bytes"
	"encoding/binary"
	"testing"
)

func pcm(samples ...int16) []byte {
	encoded := make([]byte, 0, len(samples)*pcmSampleBytes)
	for _, sample := range samples {
		encoded = binary.LittleEndian.AppendUint16(encoded, uint16(sample))
	}
	return encoded
}

func ramp(length int) []byte {
	samples := make([]int16, length)
	for index := range samples {
		samples[index] = int16(index * 10)
	}
	return pcm(samples...)
}

func TestResamplerKeepsTheStreamLengthInProportion(t *testing.T) {
	const samples = 4800
	for _, rates := range [][2]int{{48000, 16000}, {24000, 16000}, {44100, 16000}, {22050, 16000}, {8000, 16000}, {16000, 16000}} {
		output := newResampler(rates[0], rates[1]).process(ramp(samples))
		want := samples * rates[1] / rates[0]
		if got := len(output) / pcmSampleBytes; got < want-2 || got > want+2 {
			t.Errorf("%d to %d Hz: %d samples in, %d out, want about %d", rates[0], rates[1], samples, got, want)
		}
	}
}

func TestResamplerInterpolatesBetweenSamples(t *testing.T) {
	output := newResampler(8000, 16000).process(pcm(0, 100, 200, 300))
	if want := pcm(0, 50, 100, 150, 200, 250); !bytes.Equal(output, want) {
		t.Errorf("got % x, want % x", output, want)
	}
	output = newResampler(32000, 16000).process(pcm(0, 100, 200, 300, 400))
	if want := pcm(0, 200); !bytes.Equal(output, want) {
		t.Errorf("got % x, want % x", output, want)
	}
}

func TestResamplerDoesNotDependOnChunking(t *testing.T) {
	stream := ramp(2000)
	whole := newResampler(24000, 16000).process(stream)
	for _, size := range []int{1, 2, 3, 7, 160, 961} {
		chunked := newResampler(24000, 16000)
		var output []byte
		for start := 0; start < len(stream); start += size {
			output = append(output, chunked.process(stream[start:min(start+size, len(stream))])...)
		}
		if !bytes.Equal(output, whole) {
			t.Errorf("chunks of %d bytes: %d bytes out, want the %d of one chunk", size, len(output), len(whole))
		}
	}
}
