package main

// A small, strict msgpack reader and writer. The reader takes exactly one
// value; its byte strings and extension payloads alias the input.

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"unicode/utf8"
)

const (
	maxPackNesting = 128
	// The most values one message may hold.
	maxPackValues = 1 << 19
)

type packKind uint8

const (
	packNil packKind = iota
	packBool
	packInt
	packUint
	packFloat
	packString
	packBinary
	packArray
	packMap
	packExtension
)

type packValue struct {
	kind      packKind
	boolean   bool
	integer   int64
	unsigned  uint64
	float     float64
	bytes     []byte
	items     []packValue
	entries   []packEntry
	extension int8
}

type packEntry struct {
	key   packValue
	value packValue
}

var errPackTruncated = errors.New("msgpack value is truncated")

type packReader struct {
	data   []byte
	values int
}

// decodePack reads the single msgpack value that makes up data.
func decodePack(data []byte) (packValue, error) {
	reader := &packReader{data: data, values: 1}
	value, err := reader.value(0)
	if err != nil {
		return packValue{}, err
	}
	if len(reader.data) != 0 {
		return packValue{}, errors.New("bytes follow the msgpack value")
	}
	return value, nil
}

func (r *packReader) take(count uint64) ([]byte, error) {
	if count > uint64(len(r.data)) {
		return nil, errPackTruncated
	}
	taken := r.data[:count]
	r.data = r.data[count:]
	return taken, nil
}

func (r *packReader) number(size int) (uint64, error) {
	raw, err := r.take(uint64(size))
	if err != nil {
		return 0, err
	}
	switch size {
	case 1:
		return uint64(raw[0]), nil
	case 2:
		return uint64(binary.BigEndian.Uint16(raw)), nil
	case 4:
		return uint64(binary.BigEndian.Uint32(raw)), nil
	default:
		return binary.BigEndian.Uint64(raw), nil
	}
}

// reserve counts values against the limit before they are allocated.
func (r *packReader) reserve(count uint64) error {
	if count > uint64(maxPackValues-r.values) {
		return errors.New("msgpack value has too many elements")
	}
	r.values += int(count)
	return nil
}

func (r *packReader) value(depth int) (packValue, error) {
	if depth > maxPackNesting {
		return packValue{}, errors.New("msgpack value nests too deeply")
	}
	head, err := r.take(1)
	if err != nil {
		return packValue{}, err
	}
	code := head[0]
	switch {
	case code <= 0x7f:
		return packValue{kind: packInt, integer: int64(code)}, nil
	case code >= 0xe0:
		return packValue{kind: packInt, integer: int64(int8(code))}, nil
	case code >= 0x80 && code <= 0x8f:
		return r.mapping(uint64(code&0x0f), depth)
	case code >= 0x90 && code <= 0x9f:
		return r.array(uint64(code&0x0f), depth)
	case code >= 0xa0 && code <= 0xbf:
		return r.text(uint64(code & 0x1f))
	}
	switch code {
	case 0xc0:
		return packValue{kind: packNil}, nil
	case 0xc2, 0xc3:
		return packValue{kind: packBool, boolean: code == 0xc3}, nil
	case 0xc4, 0xc5, 0xc6:
		length, err := r.number(1 << (code - 0xc4))
		if err != nil {
			return packValue{}, err
		}
		raw, err := r.take(length)
		return packValue{kind: packBinary, bytes: raw}, err
	case 0xc7, 0xc8, 0xc9:
		length, err := r.number(1 << (code - 0xc7))
		if err != nil {
			return packValue{}, err
		}
		return r.extended(length)
	case 0xca:
		bits, err := r.number(4)
		return packValue{kind: packFloat, float: float64(math.Float32frombits(uint32(bits)))}, err
	case 0xcb:
		bits, err := r.number(8)
		return packValue{kind: packFloat, float: math.Float64frombits(bits)}, err
	case 0xcc, 0xcd, 0xce, 0xcf:
		number, err := r.number(1 << (code - 0xcc))
		if number > math.MaxInt64 {
			return packValue{kind: packUint, unsigned: number}, err
		}
		return packValue{kind: packInt, integer: int64(number)}, err
	case 0xd0:
		number, err := r.number(1)
		return packValue{kind: packInt, integer: int64(int8(number))}, err
	case 0xd1:
		number, err := r.number(2)
		return packValue{kind: packInt, integer: int64(int16(number))}, err
	case 0xd2:
		number, err := r.number(4)
		return packValue{kind: packInt, integer: int64(int32(number))}, err
	case 0xd3:
		number, err := r.number(8)
		return packValue{kind: packInt, integer: int64(number)}, err
	case 0xd4, 0xd5, 0xd6, 0xd7, 0xd8:
		return r.extended(1 << (code - 0xd4))
	case 0xd9, 0xda, 0xdb:
		length, err := r.number(1 << (code - 0xd9))
		if err != nil {
			return packValue{}, err
		}
		return r.text(length)
	case 0xdc, 0xdd:
		length, err := r.number(2 << (code - 0xdc))
		if err != nil {
			return packValue{}, err
		}
		return r.array(length, depth)
	case 0xde, 0xdf:
		length, err := r.number(2 << (code - 0xde))
		if err != nil {
			return packValue{}, err
		}
		return r.mapping(length, depth)
	}
	return packValue{}, fmt.Errorf("msgpack type 0x%02x is not accepted", code)
}

func (r *packReader) text(length uint64) (packValue, error) {
	raw, err := r.take(length)
	if err != nil {
		return packValue{}, err
	}
	if !utf8.Valid(raw) {
		return packValue{}, errors.New("msgpack string is not UTF-8")
	}
	return packValue{kind: packString, bytes: raw}, nil
}

func (r *packReader) extended(length uint64) (packValue, error) {
	kind, err := r.take(1)
	if err != nil {
		return packValue{}, err
	}
	raw, err := r.take(length)
	return packValue{kind: packExtension, extension: int8(kind[0]), bytes: raw}, err
}

func (r *packReader) array(length uint64, depth int) (packValue, error) {
	// Every element takes at least one byte.
	if length > uint64(len(r.data)) {
		return packValue{}, errPackTruncated
	}
	if err := r.reserve(length); err != nil {
		return packValue{}, err
	}
	items := make([]packValue, length)
	for index := range items {
		item, err := r.value(depth + 1)
		if err != nil {
			return packValue{}, err
		}
		items[index] = item
	}
	return packValue{kind: packArray, items: items}, nil
}

func (r *packReader) mapping(length uint64, depth int) (packValue, error) {
	if length > uint64(len(r.data))/2 {
		return packValue{}, errPackTruncated
	}
	if err := r.reserve(2 * length); err != nil {
		return packValue{}, err
	}
	entries := make([]packEntry, length)
	seen := make(map[string]bool, length)
	for index := range entries {
		key, err := r.value(depth + 1)
		if err != nil {
			return packValue{}, err
		}
		var name string
		switch key.kind {
		case packString:
			name = "s" + string(key.bytes)
		case packInt:
			name = fmt.Sprintf("i%d", key.integer)
		default:
			return packValue{}, errors.New("msgpack map key is neither a string nor an integer")
		}
		if seen[name] {
			return packValue{}, fmt.Errorf("duplicate msgpack map key %q", name[1:])
		}
		seen[name] = true
		value, err := r.value(depth + 1)
		if err != nil {
			return packValue{}, err
		}
		entries[index] = packEntry{key: key, value: value}
	}
	return packValue{kind: packMap, entries: entries}, nil
}

// lookup returns the value stored under a string key of a map.
func (v packValue) lookup(name string) (packValue, bool) {
	for _, entry := range v.entries {
		if entry.key.kind == packString && string(entry.key.bytes) == name {
			return entry.value, true
		}
	}
	return packValue{}, false
}

func (v packValue) isNil() bool { return v.kind == packNil }

func (v packValue) text() string { return string(v.bytes) }

func packText(text string) packValue { return packValue{kind: packString, bytes: []byte(text)} }

func packInteger(number int64) packValue { return packValue{kind: packInt, integer: number} }

func appendPack(out []byte, value packValue) []byte {
	switch value.kind {
	case packNil:
		return append(out, 0xc0)
	case packBool:
		if value.boolean {
			return append(out, 0xc3)
		}
		return append(out, 0xc2)
	case packInt:
		return appendPackInt(out, value.integer)
	case packUint:
		return binary.BigEndian.AppendUint64(append(out, 0xcf), value.unsigned)
	case packFloat:
		return binary.BigEndian.AppendUint64(append(out, 0xcb), math.Float64bits(value.float))
	case packString:
		return append(appendPackLength(out, len(value.bytes), 0xa0, 31, 0xd9, 0xda, 0xdb), value.bytes...)
	case packBinary:
		return append(appendPackLength(out, len(value.bytes), 0, -1, 0xc4, 0xc5, 0xc6), value.bytes...)
	case packExtension:
		out = appendPackLength(out, len(value.bytes), 0, -1, 0xc7, 0xc8, 0xc9)
		return append(append(out, byte(value.extension)), value.bytes...)
	case packArray:
		out = appendPackLength(out, len(value.items), 0x90, 15, 0, 0xdc, 0xdd)
		for _, item := range value.items {
			out = appendPack(out, item)
		}
		return out
	default:
		out = appendPackLength(out, len(value.entries), 0x80, 15, 0, 0xde, 0xdf)
		for _, entry := range value.entries {
			out = appendPack(appendPack(out, entry.key), entry.value)
		}
		return out
	}
}

func appendPackInt(out []byte, number int64) []byte {
	switch {
	case number >= -32 && number <= 127:
		return append(out, byte(number))
	case number >= math.MinInt8 && number <= math.MaxInt8:
		return append(out, 0xd0, byte(number))
	case number >= math.MinInt16 && number <= math.MaxInt16:
		return binary.BigEndian.AppendUint16(append(out, 0xd1), uint16(number))
	case number >= math.MinInt32 && number <= math.MaxInt32:
		return binary.BigEndian.AppendUint32(append(out, 0xd2), uint32(number))
	default:
		return binary.BigEndian.AppendUint64(append(out, 0xd3), uint64(number))
	}
}

// appendPackLength writes the head of a sized value: fixed up to fixedLimit,
// else the 8, 16 or 32 bit code, where zero means the type has no such form.
func appendPackLength(out []byte, length int, fixed byte, fixedLimit int, code8, code16, code32 byte) []byte {
	switch {
	case length <= fixedLimit:
		return append(out, fixed|byte(length))
	case length <= math.MaxUint8 && code8 != 0:
		return append(out, code8, byte(length))
	case length <= math.MaxUint16:
		return binary.BigEndian.AppendUint16(append(out, code16), uint16(length))
	default:
		return binary.BigEndian.AppendUint32(append(out, code32), uint32(length))
	}
}
