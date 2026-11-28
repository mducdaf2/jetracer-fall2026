"""Vehicle abstraction around jetracer's NvidiaRacecar.

Use ``dry_run=True`` to test the full pipeline without touching the servo/ESC.
"""
def _clamp(value, low=-1.0, high=1.0):
    return max(low, min(high, float(value)))


class Vehicle(object):
    def __init__(self, dry_run=False, steering_gain=None, steering_offset=None,
                 throttle_gain=None):
        self.dry_run = bool(dry_run)
        self.car = None
        if not self.dry_run:
            from jetracer.nvidia_racecar import NvidiaRacecar
            self.car = NvidiaRacecar()
            if steering_gain is not None:
                self.car.steering_gain = steering_gain
            if steering_offset is not None:
                self.car.steering_offset = steering_offset
            if throttle_gain is not None:
                self.car.throttle_gain = throttle_gain
        self.steering = 0.0
        self.throttle = 0.0

    def set_control(self, steering, throttle):
        self.steering = _clamp(steering)
        self.throttle = _clamp(throttle)
        if self.car is not None:
            self.car.steering = self.steering
            self.car.throttle = self.throttle

    def stop(self):
        self.set_control(0.0, 0.0)

    def describe(self):
        if self.dry_run:
            return "dry-run (no hardware)"
        return "NvidiaRacecar steering=%.3f throttle=%.3f" % (self.steering, self.throttle)
