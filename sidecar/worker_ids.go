package main

// A user id of its own for every request worker. The container then starts as
// root: the supervisor needs root to give each worker its id. The engine, and
// the sidecar once it has started both, run as the owner of the home directory.

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"syscall"
)

const (
	// workerIDsVariable set to workerIDsUnique gives every request worker a
	// user id of its own.
	workerIDsVariable = "SIDECAR_WORKER_IDS"
	workerIDsUnique   = "unique"

	homeVariable = "HOME"
	rootID       = 0
)

// engineUser returns who the engine and then the sidecar run as when spec
// gives every worker its own id: the user and group that own home, in no other
// group. It returns nil when spec does not, and both then stay as they started.
// startedAs is the user the sidecar runs as.
func engineUser(spec string, singleUse bool, startedAs int, home string) (*syscall.Credential, error) {
	switch {
	case spec == "":
		return nil, nil
	case spec != workerIDsUnique:
		return nil, fmt.Errorf("unknown value %q", spec)
	case !singleUse:
		return nil, fmt.Errorf("there are no request workers with %s=%s", requestWorkersVariable, workersShared)
	case startedAs != rootID:
		return nil, fmt.Errorf("the container must start as root, and it runs as user %d", startedAs)
	}
	directory, err := os.Stat(home)
	if err != nil {
		return nil, fmt.Errorf("%s must name the home directory, whose owner the engine runs as: %w", homeVariable, err)
	}
	if !directory.IsDir() {
		return nil, fmt.Errorf("%s must name a directory, and %s is none", homeVariable, home)
	}
	owner, ok := directory.Sys().(*syscall.Stat_t)
	if !ok || owner.Uid == rootID || owner.Gid == rootID {
		return nil, fmt.Errorf("%s must belong to a user and group other than root: the engine runs as its owner", home)
	}
	return &syscall.Credential{Uid: owner.Uid, Gid: owner.Gid}, nil
}

// runAs has command start as user, when there is one, and as the sidecar's own
// user when not.
func runAs(command *exec.Cmd, user *syscall.Credential) *exec.Cmd {
	if user != nil {
		command.SysProcAttr = &syscall.SysProcAttr{Credential: user}
	}
	return command
}

// ownIDs are the calls that change the ids of the sidecar itself.
type ownIDs struct {
	setGroups         func([]int) error
	setGroup, setUser func(int) error
}

var kernelIDs = ownIDs{setGroups: syscall.Setgroups, setGroup: syscall.Setgid, setUser: syscall.Setuid}

// become gives up root for user, for good. The user id changes last: with it
// go the capabilities that change the groups.
func (ids ownIDs) become(user *syscall.Credential) error {
	if err := ids.setGroups([]int{}); err != nil {
		return fmt.Errorf("cannot leave root's groups: %w", err)
	}
	if err := ids.setGroup(int(user.Gid)); err != nil {
		return fmt.Errorf("cannot take group %d: %w", user.Gid, err)
	}
	if err := ids.setUser(int(user.Uid)); err != nil {
		return fmt.Errorf("cannot take user %d: %w", user.Uid, err)
	}
	if ids.setUser(rootID) == nil {
		return errors.New("root could be taken back")
	}
	return nil
}
