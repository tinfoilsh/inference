FROM golang:1.27.5-alpine@sha256:373193bcdbf03ded14f4fce730caddd5fd877bebf719d7829c50a75589e45c8d AS build
WORKDIR /src
COPY go.mod go.sum *.go ./
COPY policy/ policy/
ENV GOTOOLCHAIN=local
RUN CGO_ENABLED=0 go build -mod=readonly -trimpath -buildvcs=false \
    -ldflags="-s -w -buildid=" -o /inference-sidecar .

FROM scratch
COPY --from=build /inference-sidecar /inference-sidecar
ENTRYPOINT ["/inference-sidecar"]
