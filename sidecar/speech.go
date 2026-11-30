package main

// Speech requests: a closed set of checked fields, bounded text, a pinned task.

import (
	"encoding/base64"
	"math"
	"net/http"
	"strings"
	"unicode"
)

const (
	// The longest input, in characters as speechInputLength counts them.
	speechMaxInputCharacters = 2000
	// Chinese, Japanese and Korean characters count this many times.
	speechWideCharacterWeight = 3

	speechMaxBodyBytes = 64 << 10
	// A cloning request carries a short inline reference clip.
	speechCloneMaxBodyBytes = 2 << 20

	speechMaxNameBytes        = 128
	speechMaxInstructionBytes = 2000
	speechMaxTranscriptBytes  = 4000
	speechMaxTokens           = 1 << 20
	speechMaxSampleRate       = 48000

	// The task each kind of checkpoint serves, as the speech server names it.
	speechTaskPreset = "CustomVoice"
	speechTaskClone  = "Base"

	speechInputField     = "input"
	speechTaskField      = "task_type"
	speechReferenceField = "ref_audio"
	voiceIdentifierField = "id"

	inlineAudioPrefix = "data:audio/"
	base64Marker      = ";base64,"
	dataURLSeparators = ";,"
)

// speechRule is the request shape of one kind of speech checkpoint.
type speechRule struct {
	task         string
	maxBodyBytes int
	// fields maps each accepted field to the check its value must pass.
	fields map[string]func(value any) bool
}

// speechFields are accepted by every speech route.
var speechFields = map[string]func(value any) bool{
	speechInputField:  isText,
	speechTaskField:   textWithin(speechMaxNameBytes),
	"instructions":    textWithin(speechMaxInstructionBytes),
	"language":        textWithin(speechMaxNameBytes),
	"max_new_tokens":  countWithin(speechMaxTokens),
	"model":           textWithin(speechMaxNameBytes),
	"response_format": textWithin(speechMaxNameBytes),
	"sample_rate":     countWithin(speechMaxSampleRate),
	"speed":           isNumber,
	"stream":          isBoolean,
	"stream_format":   textWithin(speechMaxNameBytes),
	"voice":           isVoice,
}

// presetSpeech speaks with the voices a checkpoint ships.
var presetSpeech = speechRule{
	task:         speechTaskPreset,
	maxBodyBytes: speechMaxBodyBytes,
	fields:       speechFields,
}

// clonedSpeech speaks with a voice taken from inline reference audio.
var clonedSpeech = speechRule{
	task:         speechTaskClone,
	maxBodyBytes: speechCloneMaxBodyBytes,
	fields: withFields(speechFields, map[string]func(value any) bool{
		speechReferenceField: isInlineAudio,
		"ref_text":           textWithin(speechMaxTranscriptBytes),
		"x_vector_only_mode": isBoolean,
	}),
}

func withFields(base, extra map[string]func(value any) bool) map[string]func(value any) bool {
	fields := map[string]func(value any) bool{}
	for name, check := range base {
		fields[name] = check
	}
	for name, check := range extra {
		fields[name] = check
	}
	return fields
}

func (rule speechRule) admit(request *http.Request) ([]byte, error) {
	body, document, err := readJSONObject(request, rule.maxBodyBytes)
	if err != nil {
		return nil, err
	}
	if err := rule.inspect(document); err != nil {
		return nil, err
	}
	return body, nil
}

func (rule speechRule) inspect(document map[string]any) error {
	if err := inspectFields(document, rule.fields); err != nil {
		return err
	}
	input, ok := document[speechInputField].(string)
	if !ok {
		return refuse(ruleFieldValue, "field %q must be a string", speechInputField)
	}
	if length := speechInputLength(input); length > speechMaxInputCharacters {
		return refuse(ruleSpeechLength,
			"input is %d characters; at most %d are accepted (Chinese, Japanese and Korean characters count as %d). Split longer text into several requests.",
			length, speechMaxInputCharacters, speechWideCharacterWeight,
		)
	}
	if task, present := document[speechTaskField].(string); present && task != rule.task {
		return refuse(ruleSpeechTask, "this endpoint only supports %s %q", speechTaskField, rule.task)
	}
	return nil
}

// speechInputLength counts text in characters, weighting wide scripts.
func speechInputLength(text string) int {
	length := 0
	for _, character := range text {
		if unicode.In(character, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul) {
			length += speechWideCharacterWeight
		} else {
			length++
		}
	}
	return length
}

func isText(value any) bool {
	_, ok := value.(string)
	return ok
}

func textWithin(limit int) func(value any) bool {
	return func(value any) bool {
		text, ok := value.(string)
		return ok && len(text) <= limit
	}
}

func isBoolean(value any) bool {
	_, ok := value.(bool)
	return ok
}

func isNumber(value any) bool {
	_, ok := value.(float64)
	return ok
}

// countWithin accepts a positive whole number up to limit.
func countWithin(limit int) func(value any) bool {
	return func(value any) bool {
		number, ok := value.(float64)
		return ok && number >= 1 && number <= float64(limit) && number == math.Trunc(number)
	}
}

// isVoice accepts a voice name, or an object that carries only its identifier.
func isVoice(value any) bool {
	if object, ok := value.(map[string]any); ok {
		if len(object) != 1 {
			return false
		}
		value = object[voiceIdentifierField]
	}
	return textWithin(speechMaxNameBytes)(value)
}

// isInlineAudio accepts reference audio only as a base64 data URL.
func isInlineAudio(value any) bool {
	reference, ok := value.(string)
	if !ok || !strings.HasPrefix(reference, inlineAudioPrefix) {
		return false
	}
	// The first separator after the media type must open the base64 marker.
	subtype := reference[len(inlineAudioPrefix):]
	payload, found := strings.CutPrefix(subtype[max(strings.IndexAny(subtype, dataURLSeparators), 0):], base64Marker)
	if !found || payload == "" {
		return false
	}
	_, err := base64.StdEncoding.Strict().DecodeString(payload)
	return err == nil
}
