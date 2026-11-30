package main

// Stage times: with SIDECAR_LOG_STAGE_TIMES=1 each part of a request's way logs
// one "stage times: <part>" line of name=value pairs, under an id they share.

import (
	"context"
	"log"
	"net/http"
	"os"
	"time"
)

const (
	stageTimesVariable = "SIDECAR_LOG_STAGE_TIMES"
	stageTimesOn       = "1"
	// stageIDLength is how much of a request's token names it in the log.
	stageIDLength = 8
)

func logsStageTimes() bool { return os.Getenv(stageTimesVariable) == stageTimesOn }

// stageTimes are the moments a request passed, as the sidecar saw them.
type stageTimes struct {
	arrived   time.Time
	admitted  time.Time // the request policy let it through
	whole     time.Time // its body had arrived in full
	connected time.Time // a worker took the connection
	answered  time.Time // the worker's answer began
	bodyBytes int
	id        string
}

func stageID(token string) string { return token[:min(len(token), stageIDLength)] }

type stageTimesKey struct{}

// stagesOf returns the request's stage times, or nil when they are not kept.
func stagesOf(ctx context.Context) *stageTimes {
	stages, _ := ctx.Value(stageTimesKey{}).(*stageTimes)
	return stages
}

func milliseconds(from, to time.Time) float64 {
	if from.IsZero() || to.IsZero() {
		return -1
	}
	return float64(to.Sub(from).Microseconds()) / 1000
}

// withStageTimes logs a request's stage times; a stage not reached reads -1.
func withStageTimes(next http.Handler) http.Handler {
	return http.HandlerFunc(func(writer http.ResponseWriter, request *http.Request) {
		stages := &stageTimes{arrived: time.Now()}
		next.ServeHTTP(writer, request.WithContext(context.WithValue(request.Context(), stageTimesKey{}, stages)))
		if stages.whole.IsZero() {
			return // answered without a worker
		}
		done := time.Now()
		// The path is quoted so that it stays on its line.
		log.Printf("stage times: sidecar id=%s path=%q policy_ms=%.2f body_ms=%.2f body_bytes=%d connect_ms=%.2f "+
			"answer_ms=%.2f tail_ms=%.2f total_ms=%.2f",
			stages.id, request.URL.Path,
			milliseconds(stages.arrived, stages.admitted), milliseconds(stages.admitted, stages.whole), stages.bodyBytes,
			milliseconds(stages.whole, stages.connected), milliseconds(stages.connected, stages.answered),
			milliseconds(stages.answered, done), milliseconds(stages.arrived, done))
	})
}
