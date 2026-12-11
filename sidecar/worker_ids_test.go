package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"syscall"
	"testing"
)

const (
	// standInVariable names the part this test binary plays when a test runs
	// it again: the sidecar that leaves root, or one of the two it starts.
	standInVariable   = "SIDECAR_TEST_STAND_IN"
	standInSidecar    = "sidecar"
	standInEngine     = "engine"
	standInSupervisor = "supervisor"

	// otherUser is a user and a group that are neither root nor a worker's.
	otherUser = 65534
)

func TestMain(m *testing.M) {
	if part := os.Getenv(standInVariable); part != "" {
		standIn(part)
		return
	}
	os.Exit(m.Run())
}

func TestWorkersGetTheirOwnIDsOnlyWhereTheSidecarCanLeaveRoot(t *testing.T) {
	home := t.TempDir()
	directory, err := os.Stat(home)
	if err != nil {
		t.Fatal(err)
	}
	owner := directory.Sys().(*syscall.Stat_t)
	absent := filepath.Join(home, "absent")
	file := filepath.Join(home, "file")
	if err := os.WriteFile(file, nil, 0o600); err != nil {
		t.Fatal(err)
	}

	for _, home := range []string{home, absent, ""} {
		if user, err := engineUser("", false, otherUser, home); user != nil || err != nil {
			t.Errorf("without the setting and with the home %q: user %v, error %v", home, user, err)
		}
	}
	refused := []struct {
		name, spec string
		singleUse  bool
		startedAs  int
		home, want string
	}{
		{"a value that is not known", "1", true, rootID, home, "unknown value"},
		{"a value with a space", " unique", true, rootID, home, "unknown value"},
		{"vLLM's own server parsing requests", workerIDsUnique, false, rootID, home, "no request workers"},
		{"a container that does not start as root", workerIDsUnique, true, otherUser, home, "must start as root"},
		{"no home directory", workerIDsUnique, true, rootID, "", homeVariable},
		{"a home directory that is not there", workerIDsUnique, true, rootID, absent, homeVariable},
		{"a home directory that belongs to root", workerIDsUnique, true, rootID, "/", "other than root"},
		{"a home that is a file", workerIDsUnique, true, rootID, file, "must name a directory"},
	}
	for _, test := range refused {
		user, err := engineUser(test.spec, test.singleUse, test.startedAs, test.home)
		if user != nil || err == nil || !strings.Contains(err.Error(), test.want) {
			t.Errorf("%s: user %v, error %v, want an error with %q", test.name, user, err, test.want)
		}
	}

	user, err := engineUser(workerIDsUnique, true, rootID, home)
	if owner.Uid == rootID || owner.Gid == rootID {
		// The tests run as root, whose directory is no home for the engine.
		if user != nil || err == nil {
			t.Errorf("a home directory of root's own: user %v, error %v", user, err)
		}
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	if user.Uid != owner.Uid || user.Gid != owner.Gid || len(user.Groups) != 0 || user.NoSetGroups {
		t.Errorf("the engine runs as %+v, want user %d and group %d and no other group", user, owner.Uid, owner.Gid)
	}
}

func TestOnlyTheEngineOfWorkersWithTheirOwnIDsStartsAsAnotherUser(t *testing.T) {
	if started := runAs(exec.Command("true"), nil); started.SysProcAttr != nil {
		t.Errorf("a command with no user to run as got %+v", started.SysProcAttr)
	}
	user := &syscall.Credential{Uid: otherUser, Gid: otherUser}
	started := runAs(exec.Command("true"), user)
	if started.SysProcAttr == nil || started.SysProcAttr.Credential != user {
		t.Fatalf("the command does not start as %+v: %+v", user, started.SysProcAttr)
	}
}

// recordedIDs stands in for the kernel: it records each change and makes the
// ones named in fails fail. Root can be taken back while keepsRoot is set.
type recordedIDs struct {
	calls     []string
	fails     []string
	keepsRoot bool
}

func (r *recordedIDs) record(call string) error {
	r.calls = append(r.calls, call)
	if slices.Contains(r.fails, call) || (call == "user 0" && !r.keepsRoot) {
		return syscall.EPERM
	}
	return nil
}

func (r *recordedIDs) ids() ownIDs {
	return ownIDs{
		setGroups: func(groups []int) error { return r.record(fmt.Sprintf("groups %v", groups)) },
		setGroup:  func(group int) error { return r.record(fmt.Sprintf("group %d", group)) },
		setUser:   func(user int) error { return r.record(fmt.Sprintf("user %d", user)) },
	}
}

func TestTheSidecarLeavesItsGroupsThenItsGroupThenItsUser(t *testing.T) {
	user := &syscall.Credential{Uid: 1234, Gid: 5678}
	tests := []struct {
		name    string
		kernel  recordedIDs
		calls   []string
		refused bool
	}{
		{"every change made", recordedIDs{}, []string{"groups []", "group 5678", "user 1234", "user 0"}, false},
		{"groups that stay", recordedIDs{fails: []string{"groups []"}}, []string{"groups []"}, true},
		{"a group that stays", recordedIDs{fails: []string{"group 5678"}}, []string{"groups []", "group 5678"}, true},
		{"a user that stays", recordedIDs{fails: []string{"user 1234"}}, []string{"groups []", "group 5678", "user 1234"}, true},
		{"root within reach", recordedIDs{keepsRoot: true}, []string{"groups []", "group 5678", "user 1234", "user 0"}, true},
	}
	for _, test := range tests {
		err := test.kernel.ids().become(user)
		if (err != nil) != test.refused || !slices.Equal(test.kernel.calls, test.calls) {
			t.Errorf("%s: error %v after %q, want an error: %v, after %q", test.name, err, test.kernel.calls, test.refused, test.calls)
		}
	}
}

// identity is what a stand-in reports about itself, and the stand-in for the
// sidecar about the two it started as well.
type identity struct {
	Users, Groups         [2]int
	OtherGroups           []int
	Left                  string
	Engine                *identity
	SignalsEngine         bool
	SignalsSupervisorAsIs bool
}

func ownIdentity() identity {
	groups, _ := os.Getgroups()
	return identity{
		Users:       [2]int{os.Getuid(), os.Geteuid()},
		Groups:      [2]int{os.Getgid(), os.Getegid()},
		OtherGroups: groups,
	}
}

// standIn plays a part until its standard input ends.
func standIn(part string) {
	report := json.NewEncoder(os.Stdout)
	switch part {
	case standInEngine:
		_ = report.Encode(ownIdentity())
	case standInSidecar:
		_ = report.Encode(leaveRootAsTheSidecarDoes())
		return
	}
	_, _ = io.Copy(io.Discard, os.Stdin)
}

// leaveRootAsTheSidecarDoes starts a stand-in for the supervisor, which stays
// root, and one for the engine under another user, then leaves root itself.
func leaveRootAsTheSidecarDoes() identity {
	user := &syscall.Credential{Uid: otherUser, Gid: otherUser}
	start := func(part string, as *syscall.Credential) (*exec.Cmd, io.Closer, io.Reader) {
		command := runAs(exec.Command(os.Args[0]), as)
		command.Env = append(os.Environ(), standInVariable+"="+part)
		input, _ := command.StdinPipe()
		output, _ := command.StdoutPipe()
		if err := command.Start(); err != nil {
			return nil, input, output
		}
		return command, input, output
	}
	supervisor, supervisorInput, _ := start(standInSupervisor, nil)
	engine, engineInput, engineOutput := start(standInEngine, user)
	defer supervisorInput.Close()
	defer engineInput.Close()
	if supervisor == nil || engine == nil {
		return identity{Left: "the stand-ins did not start"}
	}
	left := kernelIDs.become(user)
	report := ownIdentity()
	if left != nil {
		report.Left = left.Error()
	}
	report.Engine = &identity{}
	_ = json.NewDecoder(engineOutput).Decode(report.Engine)
	report.SignalsEngine = engine.Process.Signal(syscall.Signal(0)) == nil
	report.SignalsSupervisorAsIs = !errors.Is(supervisor.Process.Signal(syscall.Signal(0)), syscall.EPERM)
	return report
}

func TestTheSidecarLeavesRootForGoodOnceTheEngineRunsAsItsUser(t *testing.T) {
	if os.Geteuid() != rootID {
		t.Skip("only root can start a process as another user and leave root")
	}
	command := exec.Command(os.Args[0])
	command.Env = append(os.Environ(), standInVariable+"="+standInSidecar)
	command.Stderr = os.Stderr
	output, err := command.Output()
	if err != nil {
		t.Fatalf("the stand-in for the sidecar: %v", err)
	}
	var report identity
	if err := json.Unmarshal(output, &report); err != nil {
		t.Fatalf("the stand-in for the sidecar reported %q: %v", output, err)
	}
	if report.Left != "" {
		t.Fatalf("the sidecar did not leave root: %s", report.Left)
	}
	want := identity{Users: [2]int{otherUser, otherUser}, Groups: [2]int{otherUser, otherUser}, OtherGroups: []int{}}
	for name, got := range map[string]*identity{"the sidecar": &report, "the engine": report.Engine} {
		if got == nil || got.Users != want.Users || got.Groups != want.Groups || len(got.OtherGroups) != 0 {
			t.Errorf("%s runs as %+v, want %+v", name, got, want)
		}
	}
	if !report.SignalsEngine {
		t.Error("the sidecar cannot signal the engine it started")
	}
	// A process that is root in every user id, as the supervisor is until it
	// takes the engine's user for its real one, is out of the sidecar's reach.
	if report.SignalsSupervisorAsIs {
		t.Error("the sidecar still signals a process that is root in every user id")
	}
}
