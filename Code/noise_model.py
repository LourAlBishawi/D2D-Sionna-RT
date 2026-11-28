from math import isfinite, log10


def calc_noise(bandwidth_hz):
    if not isfinite(bandwidth_hz) or bandwidth_hz <= 0:
        raise ValueError("Bandwidth must be finite and positive.")

    k = 1.380649e-23
    temp_k = 290.0

    noise_w = k * temp_k * bandwidth_hz
    noise_dbm = 10 * log10(noise_w * 1000)

    return noise_dbm


def set_noise(sim):
    for device in sim.devices.values():
        bandwidth_hz = device.rb_bandwidth_kHz * 1000
        device.config["thermal_noise_dBm"] = calc_noise(bandwidth_hz)


def main():
    bandwidth_hz = 180000.0
    noise_dbm = calc_noise(bandwidth_hz)

    double_noise_dbm = calc_noise(2 * bandwidth_hz)
    change_db = double_noise_dbm - noise_dbm

    assert abs(change_db - 10 * log10(2)) < 1e-10

    print("------------------------------------------------------------")
    print("Bandwidth-Based Noise Model")
    print("------------------------------------------------------------")
    print("Reference temperature: 290 K")
    print(f"Resource-block bandwidth: {bandwidth_hz:.0f} Hz")
    print(f"Thermal noise: {noise_dbm:.4f} dBm")
    print(f"Receiver noise with NF = 2 dB: {noise_dbm + 2:.4f} dBm")
    print(f"Receiver noise with NF = 7 dB: {noise_dbm + 7:.4f} dBm")
    print(f"Noise increase for doubled bandwidth: {change_db:.4f} dB")
    print("Noise model check passed.")


if __name__ == "__main__":
    main()
