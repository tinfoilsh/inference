package main

// Media metrics: the image and audio parts of the chat requests the policy
// admits, appended to the metrics page. The single-use workers that process
// media report nothing, and vLLM counts media only through its processor
// cache, which they run without.

import (
	"context"
	"fmt"
	"io"
	"slices"
	"strconv"
	"strings"
	"sync"
)

const (
	mediaPartsMetric    = "tinfoil_request_media_parts_total"
	mediaPartsHelp      = "Media parts of the chat requests the request policy admits, by kind."
	mediaRequestsMetric = "tinfoil_request_media_requests_total"
	mediaRequestsHelp   = "Chat requests the request policy admits with at least one media part, by kind."
	mediaBytesMetric    = "tinfoil_request_media_part_bytes"
	mediaBytesHelp      = "Decoded size of each media part of the chat requests the request policy admits, by kind."

	base64Parameter = ";base64"
)

// mediaByteBounds are the upper bounds of the part size histogram's buckets.
var mediaByteBounds = []int64{16 << 10, 64 << 10, 256 << 10, 1 << 20, 4 << 20, 16 << 20}

// partKinds maps each media part type to its kind of media.
var partKinds = func() map[string]string {
	kinds := map[string]string{}
	for kind, types := range mediaPartTypes {
		for _, partType := range types {
			kinds[partType] = kind
		}
	}
	return kinds
}()

// mediaTally holds the decoded size of each media part of one request, by kind.
type mediaTally struct {
	sizes map[string][]int64
}

func (t *mediaTally) add(kind string, size int64) {
	if t == nil {
		return
	}
	if t.sizes == nil {
		t.sizes = map[string][]int64{}
	}
	t.sizes[kind] = append(t.sizes[kind], size)
}

type mediaTallyKey struct{}

func withMediaTally(ctx context.Context, tally *mediaTally) context.Context {
	return context.WithValue(ctx, mediaTallyKey{}, tally)
}

func mediaTallyOf(ctx context.Context) *mediaTally {
	tally, _ := ctx.Value(mediaTallyKey{}).(*mediaTally)
	return tally
}

// inlineSize returns the decoded size of a data: URL's payload.
func inlineSize(location string) int64 {
	header, payload, found := strings.Cut(strings.TrimPrefix(location, inlineMediaScheme), ",")
	if !found {
		return 0
	}
	if len(header) >= len(base64Parameter) && strings.EqualFold(header[len(header)-len(base64Parameter):], base64Parameter) {
		return base64Size(payload)
	}
	return percentDecodedSize(payload)
}

// percentDecodedSize returns how many bytes a percent-encoded text holds.
func percentDecodedSize(text string) int64 {
	size := int64(len(text))
	for i := 0; i+2 < len(text); i++ {
		if text[i] == '%' && isHex(text[i+1]) && isHex(text[i+2]) {
			size -= 2
			i += 2
		}
	}
	return size
}

func isHex(c byte) bool {
	return '0' <= c && c <= '9' || 'a' <= c && c <= 'f' || 'A' <= c && c <= 'F'
}

// base64Size returns how many bytes a padded or unpadded base64 text holds.
// The decoders skip line breaks, so they hold nothing.
func base64Size(text string) int64 {
	text = strings.TrimRight(text, "=\r\n")
	symbols := len(text) - strings.Count(text, "\n") - strings.Count(text, "\r")
	return int64(symbols) * 3 / 4
}

type mediaHistogram struct {
	buckets []uint64
	sum     int64
	count   uint64
}

type mediaCounters struct {
	mu sync.Mutex
	// kinds are written before any request carries them, so a scrape tells
	// none from unreported.
	kinds    []string
	parts    map[string]uint64
	requests map[string]uint64
	sizes    map[string]*mediaHistogram
}

func newMediaCounters(kinds []string) *mediaCounters {
	counters := &mediaCounters{parts: map[string]uint64{}, requests: map[string]uint64{}, sizes: map[string]*mediaHistogram{}}
	for _, kind := range kinds {
		if _, known := mediaPartTypes[kind]; known && !slices.Contains(counters.kinds, kind) {
			counters.kinds = append(counters.kinds, kind)
		}
	}
	slices.Sort(counters.kinds)
	for _, kind := range counters.kinds {
		counters.sizes[kind] = &mediaHistogram{buckets: make([]uint64, len(mediaByteBounds))}
	}
	return counters
}

// add counts the parts of one admitted request.
func (c *mediaCounters) add(tally *mediaTally) {
	if c == nil || tally == nil || len(tally.sizes) == 0 {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for kind, sizes := range tally.sizes {
		histogram, known := c.sizes[kind]
		if !known {
			continue
		}
		c.requests[kind]++
		c.parts[kind] += uint64(len(sizes))
		for _, size := range sizes {
			histogram.sum += size
			histogram.count++
			for i, bound := range mediaByteBounds {
				if size <= bound {
					histogram.buckets[i]++
					break
				}
			}
		}
	}
}

// write appends the counters to a page.
func (c *mediaCounters) write(page io.Writer) {
	if c == nil || len(c.kinds) == 0 {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, counter := range []struct {
		name, help string
		values     map[string]uint64
	}{{mediaPartsMetric, mediaPartsHelp, c.parts}, {mediaRequestsMetric, mediaRequestsHelp, c.requests}} {
		fmt.Fprintf(page, "# HELP %s %s\n# TYPE %s counter\n", counter.name, counter.help, counter.name)
		for _, kind := range c.kinds {
			fmt.Fprintf(page, "%s{kind=%q} %d\n", counter.name, kind, counter.values[kind])
		}
	}
	fmt.Fprintf(page, "# HELP %s %s\n# TYPE %s histogram\n", mediaBytesMetric, mediaBytesHelp, mediaBytesMetric)
	for _, kind := range c.kinds {
		histogram := c.sizes[kind]
		var cumulative uint64
		for i, bound := range mediaByteBounds {
			cumulative += histogram.buckets[i]
			fmt.Fprintf(page, "%s_bucket{kind=%q,le=%q} %d\n", mediaBytesMetric, kind, strconv.FormatInt(bound, 10), cumulative)
		}
		fmt.Fprintf(page, "%s_bucket{kind=%q,le=\"+Inf\"} %d\n", mediaBytesMetric, kind, histogram.count)
		fmt.Fprintf(page, "%s_sum{kind=%q} %d\n", mediaBytesMetric, kind, histogram.sum)
		fmt.Fprintf(page, "%s_count{kind=%q} %d\n", mediaBytesMetric, kind, histogram.count)
	}
}
