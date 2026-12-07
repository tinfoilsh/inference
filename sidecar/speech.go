package main

// Speech requests: a closed set of checked fields is forwarded, with bounded
// text and a pinned task; a field outside the set is left out.

import (
	"encoding/base64"
	"math"
	"net/http"
	"slices"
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
	// The speeds the speech server's request model accepts.
	speechMinSpeed = 0.25
	speechMaxSpeed = 4.0

	// The task each kind of checkpoint serves, as the speech server names it.
	speechTaskPreset = "CustomVoice"
	speechTaskClone  = "Base"

	speechInputField     = "input"
	speechTaskField      = "task_type"
	speechReferenceField = "ref_audio"
	// speechLengthCode is the documented error code of an input over the limit.
	speechLengthCode     = "string_above_max_length"
	voiceIdentifierField = "id"

	inlineAudioPrefix = "data:audio/"
	base64Marker      = ";base64,"
	dataURLSeparators = ";,"
)

// The formats the speech server's request model accepts.
var (
	speechAudioFormats  = []string{"wav", "pcm", "flac", "mp3", "opus"}
	speechStreamFormats = []string{"sse", "audio"}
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
	"response_format": oneOf(speechAudioFormats),
	"sample_rate":     countWithin(speechMaxSampleRate),
	"speed":           numberWithin(speechMinSpeed, speechMaxSpeed),
	"stream":          isBoolean,
	"stream_format":   oneOf(speechStreamFormats),
	"voice":           isVoice,
}

// cloningFields choose a voice by reference. A route that does not list one
// refuses it: leaving it out would speak in another voice than the caller asked.
var cloningFields = []string{
	"ref_audio", "ref_audio_2", "ref_audio_codes", "ref_text", "references", "speaker_embedding", "x_vector_only_mode",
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
	unlisted, err := rule.inspect(document)
	if err != nil {
		return nil, err
	}
	if len(unlisted) > 0 {
		return editMembers(body, nil, unlisted...)
	}
	return body, nil
}

// inspect returns the fields the route does not list, which are not forwarded:
// the speech server ignores a field it does not know.
func (rule speechRule) inspect(document map[string]any) (unlisted []string, err error) {
	for name, value := range document {
		check, listed := rule.fields[name]
		switch {
		case !listed && slices.Contains(cloningFields, name):
			return nil, refuse(ruleField, "field %q is not accepted", name)
		case !listed:
			unlisted = append(unlisted, name)
		case value != nil && !check(value):
			return nil, refuse(ruleFieldValue, "field %q has a value that is not accepted", name)
		}
	}
	input, ok := document[speechInputField].(string)
	if !ok {
		return nil, refuse(ruleFieldValue, "field %q must be a string", speechInputField)
	}
	if length := speechInputLength(input); length > speechMaxInputCharacters {
		refused := refuse(ruleSpeechLength,
			"input is %d characters; at most %d are accepted (Chinese, Japanese and Korean characters count as %d). Split longer text into several requests.",
			length, speechMaxInputCharacters, speechWideCharacterWeight,
		)
		refused.code, refused.param = speechLengthCode, speechInputField
		return nil, refused
	}
	if task, present := document[speechTaskField].(string); present && task != rule.task {
		return nil, refuse(ruleSpeechTask, "this endpoint only supports %s %q", speechTaskField, rule.task)
	}
	return unlisted, nil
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

// oneOf accepts one of the listed texts.
func oneOf(texts []string) func(value any) bool {
	return func(value any) bool {
		text, ok := value.(string)
		return ok && slices.Contains(texts, text)
	}
}

// numberWithin accepts a number from least to most.
func numberWithin(least, most float64) func(value any) bool {
	return func(value any) bool {
		number, ok := value.(float64)
		return ok && number >= least && number <= most
	}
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
