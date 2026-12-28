//go:build windows

package telemetry

import "syscall"

// CPUSeconds is the CPU this process has used, user and system (Python's time.process_time()).
func CPUSeconds() float64 {
	var creation, exit, kernel, user syscall.Filetime
	process, err := syscall.GetCurrentProcess()
	if err != nil {
		return 0
	}
	if err := syscall.GetProcessTimes(process, &creation, &exit, &kernel, &user); err != nil {
		return 0
	}
	ticks := func(t syscall.Filetime) float64 {
		return float64(uint64(t.HighDateTime)<<32|uint64(t.LowDateTime)) / 1e7
	}
	return ticks(kernel) + ticks(user)
}
