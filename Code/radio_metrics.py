from math import isfinite, log2


def calc_metrics(sinr_db, bandwidth_hz, threshold_db):
    if not isfinite(sinr_db):
        raise ValueError("SINR must be finite.")

    if not isfinite(bandwidth_hz) or bandwidth_hz <= 0:
        raise ValueError("Bandwidth must be finite and positive.")

    if not isfinite(threshold_db):
        raise ValueError("SINR threshold must be finite.")

    sinr_linear = 10 ** (sinr_db / 10)

    se = log2(1 + sinr_linear)
    rate_bps = bandwidth_hz * se
    outage = sinr_db < threshold_db

    return {
        "spectral_efficiency_bps_hz": se,
        "ideal_rate_bps": rate_bps,
        "ideal_rate_mbps": rate_bps / 1000000,
        "sinr_outage": outage
    }


def main():
    bandwidth_hz = 180000.0
    threshold_db = 0.0

    result = calc_metrics(0.0, bandwidth_hz, threshold_db)

    assert abs(result["spectral_efficiency_bps_hz"] - 1.0) < 1e-12
    assert abs(result["ideal_rate_bps"] - 180000.0) < 1e-6
    assert result["sinr_outage"] is False

    low = calc_metrics(-1.0, bandwidth_hz, threshold_db)
    assert low["sinr_outage"] is True

    print("------------------------------------------------------------")
    print("Radio Metrics Validation")
    print("------------------------------------------------------------")
    print("SINR: 0.00 dB")
    print("Bandwidth: 180000 Hz")
    print(f"Spectral efficiency: {result['spectral_efficiency_bps_hz']:.4f} bit/s/Hz")
    print(f"Ideal Shannon rate: {result['ideal_rate_mbps']:.4f} Mbit/s")
    print(f"SINR outage: {result['sinr_outage']}")
    print("All metric checks passed.")


if __name__ == "__main__":
    main()
