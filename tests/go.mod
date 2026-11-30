module github.com/tinfoilsh/inference/tests

go 1.27.3

require (
	github.com/tinfoilsh/inference/sidecar v0.0.0
	github.com/tinfoilsh/tinfoil-config v0.3.0
)

require (
	github.com/creasty/defaults v1.8.0 // indirect
	github.com/distribution/reference v0.6.0 // indirect
	github.com/opencontainers/go-digest v1.0.0 // indirect
	golang.org/x/mod v0.22.0 // indirect
)

replace github.com/tinfoilsh/inference/sidecar => ../sidecar
