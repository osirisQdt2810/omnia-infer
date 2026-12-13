package main

import (
	"fmt"
	"log"
	"strings"
)

// Carrying out the coordinator's commands (PROCESS.md, agent.proto): a place is idempotent on
// (replica id, generation) within an epoch, checked by the agent's own look before anything
// starts, and reported SPAWNED (with its pid) before READY, or FAILED with a reason code; an
// unload stops the run (cancelling its start) and says STOPPED.

func (a *Agent) place(command *PlaceCommand) {
	order, launch := command.Order, command.Launch
	if order == nil || launch == nil {
		log.Printf("agent: a place with no order or launch; skipped")
		return
	}
	failed := func(code, detail string) {
		a.emit(AgentEvent{Kind: "EVENT_KIND_FAILED", ReplicaID: order.ReplicaID,
			Generation: order.Generation, ReasonCode: code, Detail: detail})
	}
	a.mu.Lock()
	draining := a.draining
	a.mu.Unlock()
	if draining {
		failed("REASON_CODE_START_FAILED", fmt.Sprintf("agent %s is draining", a.o.AgentID))
		return
	}
	if launch.HealthPath == "" || launch.ReadyTimeoutSeconds <= 0 || len(launch.Argv) == 0 {
		failed("REASON_CODE_INVALID_LAUNCH", "a launch needs argv, health_path and ready_timeout_seconds")
		return
	}
	a.mu.Lock()
	previous := a.book[order.ReplicaID]
	if previous != nil && a.current[order.ReplicaID] && previous.Generation >= order.Generation {
		a.mu.Unlock()
		return // this generation is already placed
	}
	run := NewRun(*order, a.placed(*launch))
	a.book[order.ReplicaID] = run
	a.current[order.ReplicaID] = true
	a.mu.Unlock()
	if previous != nil {
		previous.Cancel()
	}
	go a.start(run, previous)
}

// placed: a node's launch with the coordinator's folder tokens made its own.
func (a *Agent) placed(launch WorkerLaunch) WorkerLaunch {
	if !a.o.Remote() {
		return launch
	}
	swap := strings.NewReplacer("${OMNIA_HOME}", a.o.Home, "${OMNIA_MODELS}", a.o.ModelsDir)
	argv := make([]string, len(launch.Argv))
	for i, arg := range launch.Argv {
		argv[i] = swap.Replace(arg)
	}
	env := map[string]string{}
	for k, v := range launch.Env {
		env[k] = swap.Replace(v)
	}
	dirs := make([]string, len(launch.LibraryDirs))
	for i, dir := range launch.LibraryDirs {
		dirs[i] = swap.Replace(dir)
	}
	launch.Argv, launch.Env, launch.LibraryDirs = argv, env, dirs
	return launch
}

func (a *Agent) start(run *Run, previous *Run) {
	order := run.Order
	failed := func(code, detail string) {
		a.emit(AgentEvent{Kind: "EVENT_KIND_FAILED", ReplicaID: order.ReplicaID,
			Generation: order.Generation, ReasonCode: code, Detail: detail})
	}
	if previous != nil {
		previous.Stop("replaced by a newer generation")
	}
	if code, detail := a.recheck(order, run.Launch); code != "" {
		run.Fail()
		failed(code, detail)
		return
	}
	if !a.isCurrent(run) || run.Cancelled() {
		run.Fail()
		failed("REASON_CODE_START_FAILED", order.ReplicaID+" was stopped while starting")
		return
	}
	pid, err := run.Spawn()
	if err != nil {
		run.Fail()
		failed("REASON_CODE_START_FAILED", err.Error())
		return
	}
	a.emit(AgentEvent{Kind: "EVENT_KIND_SPAWNED", ReplicaID: order.ReplicaID,
		Generation: order.Generation, PID: U32(pid)})
	if err := run.AwaitReady(); err != nil {
		run.Stop("startup failed")
		failed("REASON_CODE_START_FAILED", err.Error())
		return
	}
	a.emit(AgentEvent{Kind: "EVENT_KIND_READY", ReplicaID: order.ReplicaID,
		Generation: order.Generation})
}

func (a *Agent) isCurrent(run *Run) bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.book[run.Order.ReplicaID] == run
}

// recheck is the agent's own look before a start: the device is its own, a new model may start
// there, the memory the launch holds is free, and the port is free. "" : go.
func (a *Agent) recheck(order LoadOrder, launch WorkerLaunch) (string, string) {
	if order.Device == nil {
		return "REASON_CODE_START_FAILED", "the order names no device"
	}
	wanted := order.Device.ID()
	var found *Device
	for _, slice := range a.o.Slices {
		for _, d := range a.readDevices(slice) {
			if d.ID() == wanted {
				device := d
				found = &device
			}
		}
	}
	if found == nil {
		return "REASON_CODE_START_FAILED", fmt.Sprintf("%s is not a device of agent %s", wanted, a.o.AgentID)
	}
	if e := eligibility(*found); !e.Eligible {
		code := "REASON_CODE_START_FAILED"
		if e.Code == "ELIGIBILITY_CODE_FOREIGN" {
			code = "REASON_CODE_IN_USE_BY_ANOTHER_USER"
		}
		return code, wanted + ": " + e.Detail
	}
	free := int64(found.MemoryTotalMiB) - int64(found.MemoryUsedMiB)
	if launch.DeviceMiB > 0 && found.MemoryTotalMiB > 0 && int64(launch.DeviceMiB) > free {
		return "REASON_CODE_INSUFFICIENT_MEMORY", fmt.Sprintf(
			"%s has %d MiB free; %s holds %d MiB", wanted, free, order.Model, uint32(launch.DeviceMiB))
	}
	if order.Port > 0 && !portFree(order.Port) {
		return "REASON_CODE_PORT_IN_USE", fmt.Sprintf("port %d is taken on this machine", uint32(order.Port))
	}
	return "", ""
}

// unload stops run generation of replica id (cancelling its start), then says STOPPED; for a
// run it does not hold, only says it.
func (a *Agent) unload(command UnloadCommand) {
	a.mu.Lock()
	run := a.book[command.ReplicaID]
	a.mu.Unlock()
	if run != nil && run.Generation == command.Generation {
		run.Cancel()
		reason := command.Reason
		if reason == "" {
			reason = "unloaded by the coordinator"
		}
		run.Stop(reason)
		a.mu.Lock()
		if a.book[command.ReplicaID] == run {
			delete(a.book, command.ReplicaID)
			delete(a.current, command.ReplicaID)
		}
		a.mu.Unlock()
	}
	a.emit(AgentEvent{Kind: "EVENT_KIND_STOPPED", ReplicaID: command.ReplicaID,
		Generation: command.Generation})
}

// unloadAll stops every run it holds.
func (a *Agent) unloadAll(reason string) {
	a.mu.Lock()
	runs := make([]*Run, 0, len(a.book))
	for _, run := range a.book {
		runs = append(runs, run)
	}
	a.mu.Unlock()
	done := make(chan struct{}, len(runs))
	for _, run := range runs {
		go func(r *Run) {
			r.Cancel()
			r.Stop(reason)
			done <- struct{}{}
		}(run)
	}
	for range runs {
		<-done
	}
}
