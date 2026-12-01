package main

// Transcription requests: the route reads the multipart form itself, accepts
// one file and a closed set of text fields, and forwards a form it wrote.

import (
	"bytes"
	"errors"
	"io"
	"math"
	"mime"
	"mime/multipart"
	"net/http"
	"net/textproto"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

const (
	// The model server's own limit on an upload.
	transcriptionMaxFileBytes  = 25 << 20
	transcriptionMaxFormBytes  = transcriptionMaxFileBytes + 1<<20
	transcriptionMaxFieldBytes = 16 << 10
	transcriptionMaxParts      = 32
	maxFormTrailerBytes        = 2

	formContentType     = "multipart/form-data"
	boundaryParameter   = "boundary"
	fileField           = "file"
	granularitiesField  = "timestamp_granularities[]"
	transferEncoding    = "Content-Transfer-Encoding"
	forwardedFileHeader = `form-data; name="file"; filename="audio"`
	forwardedFileType   = "application/octet-stream"
)

// transcriptionFields maps a text field to what forwards or refuses its value.
var transcriptionFields = map[string]func(value string) (string, bool){
	"frequency_penalty":             formNumber,
	"language":                      formText(speechMaxNameBytes),
	"max_completion_tokens":         formInteger,
	"min_p":                         formNumber,
	"model":                         formText(speechMaxNameBytes),
	"presence_penalty":              formNumber,
	"prompt":                        formText(transcriptionMaxFieldBytes),
	"repetition_penalty":            formNumber,
	"response_format":               formText(speechMaxNameBytes),
	"seed":                          formInteger,
	"stream":                        formBoolean,
	"stream_continuous_usage_stats": formBoolean,
	"stream_include_usage":          formBoolean,
	"temperature":                   formNumber,
	"to_language":                   formText(speechMaxNameBytes),
	"top_k":                         formInteger,
	"top_p":                         formNumber,
	granularitiesField:              formChoice("segment", "word"),
}

// repeatableFields may appear more than once in a form.
var repeatableFields = []string{granularitiesField}

// identityEncodings leave a part's bytes as they are; client libraries name them.
var identityEncodings = []string{"7bit", "8bit", "binary"}

func admitTranscription(request *http.Request) ([]byte, error) {
	mediaType, parameters, err := mime.ParseMediaType(request.Header.Get("Content-Type"))
	if err != nil || mediaType != formContentType || parameters[boundaryParameter] == "" {
		return nil, refuseWith(ruleContentType, http.StatusUnsupportedMediaType, "Content-Type must be multipart/form-data")
	}
	body := &boundedBody{reader: http.MaxBytesReader(nil, request.Body, transcriptionMaxFormBytes)}
	reader := multipart.NewReader(body, parameters[boundaryParameter])

	var form bytes.Buffer
	writer := multipart.NewWriter(&form)
	seen := map[string]bool{}
	for parts := 0; ; parts++ {
		part, err := reader.NextRawPart()
		if errors.Is(err, io.EOF) {
			break
		}
		if err != nil {
			return nil, body.refusal()
		}
		if parts == transcriptionMaxParts {
			return nil, refuse(ruleForm, "the form has more than %d parts", transcriptionMaxParts)
		}
		name := part.FormName()
		if seen[name] && !slices.Contains(repeatableFields, name) {
			return nil, refuse(ruleForm, "form field %q is repeated", name)
		}
		seen[name] = true
		for _, encoding := range part.Header.Values(transferEncoding) {
			if !slices.Contains(identityEncodings, strings.ToLower(strings.TrimSpace(encoding))) {
				return nil, refuse(ruleForm, "form field %q has a %s that is not accepted", name, transferEncoding)
			}
		}
		if name == fileField {
			if err := forwardFile(writer, part, body); err != nil {
				return nil, err
			}
			continue
		}
		forwarded, accepted := transcriptionFields[name]
		if !accepted {
			return nil, refuse(ruleField, "form field %q is not accepted", name)
		}
		if isUpload(part) {
			return nil, refuse(ruleFieldValue, "form field %q must be text", name)
		}
		value, err := io.ReadAll(io.LimitReader(part, transcriptionMaxFieldBytes+1))
		if err != nil {
			return nil, body.refusal()
		}
		text, valid := forwarded(string(value))
		if len(value) > transcriptionMaxFieldBytes || !utf8.Valid(value) || !valid {
			return nil, refuse(ruleFieldValue, "form field %q has a value that is not accepted", name)
		}
		if err := writer.WriteField(name, text); err != nil {
			return nil, err
		}
	}
	if !seen[fileField] {
		return nil, refuse(ruleFormFile, "form field %q is required", fileField)
	}
	// Nothing but a line ending belongs after the last part.
	rest, err := io.ReadAll(io.LimitReader(body, maxFormTrailerBytes+1))
	if err != nil || len(rest) > maxFormTrailerBytes || strings.Trim(string(rest), "\r\n") != "" {
		return nil, refuse(ruleForm, "the form has content after its last part")
	}
	if err := writer.Close(); err != nil {
		return nil, err
	}
	request.Header.Set("Content-Type", writer.FormDataContentType())
	return form.Bytes(), nil
}

// isUpload reports whether a part names a file; an empty name counts.
func isUpload(part *multipart.Part) bool {
	_, parameters, err := mime.ParseMediaType(part.Header.Get("Content-Disposition"))
	_, named := parameters["filename"]
	return err == nil && named
}

// forwardFile copies an upload to the outgoing form with a fixed name and type.
func forwardFile(writer *multipart.Writer, part *multipart.Part, body *boundedBody) error {
	if !isUpload(part) {
		return refuse(ruleFormFile, "form field %q must be a file upload", fileField)
	}
	header := textproto.MIMEHeader{}
	header.Set("Content-Disposition", forwardedFileHeader)
	header.Set("Content-Type", forwardedFileType)
	forwarded, err := writer.CreatePart(header)
	if err != nil {
		return err
	}
	size, err := io.Copy(forwarded, io.LimitReader(part, transcriptionMaxFileBytes+1))
	switch {
	case err != nil:
		return body.refusal()
	case size > transcriptionMaxFileBytes:
		return refuseWith(ruleBodySize, http.StatusRequestEntityTooLarge, "the file is too large")
	case size == 0:
		return refuse(ruleFormFile, "the file is empty")
	}
	return nil
}

// boundedBody reads a request body and remembers whether it hit its limit.
type boundedBody struct {
	reader   io.Reader
	tooLarge bool
	stopped  *bodyRefusal
}

func (b *boundedBody) Read(buffer []byte) (int, error) {
	count, err := b.reader.Read(buffer)
	var limit *http.MaxBytesError
	if errors.As(err, &limit) {
		b.tooLarge = true
	}
	// A body that gave out as it arrived says why.
	errors.As(err, &b.stopped)
	return count, err
}

// refusal explains a form that could not be read to its end.
func (b *boundedBody) refusal() error {
	switch {
	case b.tooLarge:
		return refuseWith(ruleBodySize, http.StatusRequestEntityTooLarge, "request body is too large")
	case b.stopped != nil:
		return refuseWith(ruleBodyRead, b.stopped.status, b.stopped.reason)
	}
	return refuse(ruleForm, "the form cannot be read")
}

func formText(limit int) func(value string) (string, bool) {
	return func(value string) (string, bool) {
		return value, len(value) <= limit
	}
}

// formNumber forwards a finite number in one spelling.
func formNumber(value string) (string, bool) {
	number, err := strconv.ParseFloat(strings.TrimSpace(value), 64)
	if err != nil || math.IsNaN(number) || math.IsInf(number, 0) {
		return "", false
	}
	return strconv.FormatFloat(number, 'g', -1, 64), true
}

// formInteger forwards a whole number in decimal.
func formInteger(value string) (string, bool) {
	number, err := strconv.ParseInt(strings.TrimSpace(value), 10, 64)
	if err != nil {
		return "", false
	}
	return strconv.FormatInt(number, 10), true
}

// formBoolean forwards "true" or "false".
func formBoolean(value string) (string, bool) {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "true":
		return "true", true
	case "false":
		return "false", true
	}
	return "", false
}

func formChoice(choices ...string) func(value string) (string, bool) {
	return func(value string) (string, bool) {
		return value, slices.Contains(choices, value)
	}
}
