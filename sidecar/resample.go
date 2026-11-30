package main

import "encoding/binary"

const pcmSampleBytes = 2

// resampler converts a stream of 16-bit little-endian mono audio between
// sample rates by linear interpolation. Both rates must be positive.
type resampler struct {
	// step is the input samples the read position moves per output sample.
	step float64
	// position is the next read position, counted from the carried sample.
	position float64
	previous int16
	primed   bool
	// pending holds the first byte of a sample split across two chunks.
	pending    byte
	hasPending bool
}

func newResampler(sourceRate, targetRate int) *resampler {
	return &resampler{step: float64(sourceRate) / float64(targetRate)}
}

// process returns the resampled form of one chunk.
func (r *resampler) process(chunk []byte) []byte {
	if r.hasPending {
		chunk = append([]byte{r.pending}, chunk...)
		r.hasPending = false
	}
	if len(chunk)%pcmSampleBytes == 1 {
		r.pending, r.hasPending = chunk[len(chunk)-1], true
		chunk = chunk[:len(chunk)-1]
	}
	if len(chunk) == 0 {
		return nil
	}

	// With a carried sample at index 0, position indexes one unbroken stream.
	carried := 0
	if r.primed {
		carried = 1
	}
	samples := make([]int16, carried+len(chunk)/pcmSampleBytes)
	samples[0] = r.previous
	for index := carried; index < len(samples); index++ {
		samples[index] = int16(binary.LittleEndian.Uint16(chunk[(index-carried)*pcmSampleBytes:]))
	}

	last := float64(len(samples) - 1)
	output := make([]byte, 0, (int(last/r.step)+1)*pcmSampleBytes)
	for r.position < last {
		index := int(r.position)
		fraction := r.position - float64(index)
		sample := float64(samples[index])*(1-fraction) + float64(samples[index+1])*fraction
		output = binary.LittleEndian.AppendUint16(output, uint16(int16(sample)))
		r.position += r.step
	}

	r.previous, r.primed = samples[len(samples)-1], true
	r.position -= last
	return output
}
