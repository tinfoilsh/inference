package main

import (
	"bytes"
	"encoding/hex"
	"strings"
	"testing"
)

func mustHex(t *testing.T, text string) []byte {
	t.Helper()
	decoded, err := hex.DecodeString(strings.ReplaceAll(text, " ", ""))
	if err != nil {
		t.Fatal(err)
	}
	return decoded
}

func TestPackRoundTrip(t *testing.T) {
	// {"a": [1, -1, 300, nil, true, 1.5, "x"], 7: ext(3, 0x0102), "b": bin(0xff)}
	encoded := mustHex(t, "83 a161 97 01 ff cd012c c0 c3 cb3ff8000000000000 a178 07 c7020301 02 a162 c401ff")
	decoded, err := decodePack(encoded)
	if err != nil {
		t.Fatal(err)
	}
	list, _ := decoded.lookup("a")
	if len(list.items) != 7 || list.items[2].integer != 300 || list.items[5].float != 1.5 || list.items[6].text() != "x" {
		t.Fatalf("unexpected list %+v", list)
	}
	again, err := decodePack(appendPack(nil, decoded))
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(appendPack(nil, again), appendPack(nil, decoded)) {
		t.Fatal("re-encoding is not stable")
	}
}

func TestPackRefusals(t *testing.T) {
	cases := map[string]string{
		"trailing bytes":      "c0 c0",
		"truncated string":    "a3 6162",
		"truncated array":     "92 01",
		"oversized array":     "dd ffffffff",
		"oversized map":       "df ffffffff",
		"duplicate key":       "82 a161 01 a161 02",
		"invalid UTF-8":       "a1 ff",
		"binary map key":      "81 c40161 01",
		"reserved type":       "c1",
		"missing ext payload": "d6 03 0102",
		"empty":               "",
	}
	for name, encoded := range cases {
		if _, err := decodePack(mustHex(t, encoded)); err == nil {
			t.Errorf("%s was accepted", name)
		}
	}
}

func TestPackNestingIsBounded(t *testing.T) {
	deep := bytes.Repeat([]byte{0x91}, maxPackNesting+2)
	deep = append(deep, 0xc0)
	if _, err := decodePack(deep); err == nil {
		t.Fatal("a deeply nested value was accepted")
	}
}

func TestPackIntegerWidths(t *testing.T) {
	for _, number := range []int64{0, 127, 128, -32, -33, 255, 256, 65535, 65536, -32768, -32769, 1 << 40, -(1 << 40)} {
		decoded, err := decodePack(appendPackInt(nil, number))
		if err != nil || decoded.kind != packInt || decoded.integer != number {
			t.Errorf("%d came back as %+v (%v)", number, decoded, err)
		}
	}
}

func TestPackDeclaredLengthsCountAgainstTheLimit(t *testing.T) {
	// An array that declares more elements than the limit, with one byte each.
	declared := uint32(maxPackValues + 1)
	wide := append([]byte{0xdd, byte(declared >> 24), byte(declared >> 16), byte(declared >> 8), byte(declared)},
		bytes.Repeat([]byte{0xc0}, int(declared))...)
	if _, err := decodePack(wide); err == nil {
		t.Fatal("an array longer than the value limit was accepted")
	}
	// Many small arrays whose lengths add up past the limit.
	const inner = 1 << 15
	nested := []byte{0xdc, 0x00, byte(maxPackValues/inner + 1)}
	for range maxPackValues/inner + 1 {
		nested = append(nested, 0xdc, byte(inner>>8), byte(inner&0xff))
		nested = append(nested, bytes.Repeat([]byte{0xc0}, inner)...)
	}
	if _, err := decodePack(nested); err == nil {
		t.Fatal("arrays that add up past the value limit were accepted")
	}
}
