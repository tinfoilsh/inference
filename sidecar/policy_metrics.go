package main

// Request policy metrics: refusals by rule, or what count mode would refuse,
// and the media of admitted requests, appended to the metrics page.

import (
	"bytes"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strconv"
	"sync"
)

const (
	refusalsMetric = "tinfoil_request_policy_refusals_total"
	refusalsHelp   = "Requests the request policy refused, or would have refused when it only counts, by rule."
	// ruleInternal labels a failure that no rule explains.
	ruleInternal = "internal"
)

type refusalCounters struct {
	mu     sync.Mutex
	counts map[string]uint64
}

func newRefusalCounters() *refusalCounters {
	return &refusalCounters{counts: map[string]uint64{}}
}

// add counts one request that err refuses.
func (c *refusalCounters) add(err error) {
	rule := ruleInternal
	if refused, ok := err.(*refusal); ok {
		rule = refused.rule
	}
	c.mu.Lock()
	c.counts[rule]++
	c.mu.Unlock()
}

// write appends the counters to a page; enforced tells refusing from counting.
func (c *refusalCounters) write(page io.Writer, enforced bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	rules := make([]string, 0, len(c.counts))
	for rule := range c.counts {
		rules = append(rules, rule)
	}
	slices.Sort(rules)
	fmt.Fprintf(page, "# HELP %s %s\n# TYPE %s counter\n", refusalsMetric, refusalsHelp, refusalsMetric)
	for _, rule := range rules {
		fmt.Fprintf(page, "%s{rule=%q,enforced=%q} %d\n", refusalsMetric, rule, strconv.FormatBool(enforced), c.counts[rule])
	}
}

// bufferedResponse holds a response until it is complete.
type bufferedResponse struct {
	header http.Header
	status int
	body   bytes.Buffer
}

func (b *bufferedResponse) Header() http.Header { return b.header }

func (b *bufferedResponse) WriteHeader(status int) {
	if b.status == 0 {
		b.status = status
	}
}

func (b *bufferedResponse) Write(content []byte) (int, error) {
	b.WriteHeader(http.StatusOK)
	return b.body.Write(content)
}

// serveMetrics answers with the page from next, then the policy's counters.
func (p requestPolicy) serveMetrics(next http.Handler, writer http.ResponseWriter, request *http.Request) {
	// The page must arrive as text to be extended.
	request.Header.Del("Accept-Encoding")
	page := &bufferedResponse{header: http.Header{}}
	next.ServeHTTP(page, request)
	page.WriteHeader(http.StatusOK)
	if page.status == http.StatusOK && page.header.Get("Content-Encoding") == "" {
		if content := page.body.Bytes(); len(content) > 0 && content[len(content)-1] != '\n' {
			page.body.WriteByte('\n')
		}
		p.refusals.write(&page.body, !p.countOnly)
		p.media.write(&page.body)
	}
	for name, values := range page.header {
		writer.Header()[name] = values
	}
	writer.Header().Set("Content-Length", strconv.Itoa(page.body.Len()))
	writer.WriteHeader(page.status)
	_, _ = writer.Write(page.body.Bytes())
}
