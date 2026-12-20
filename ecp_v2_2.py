import numpy as np


class ECPv22Detector:
    """
    Elf City Process (ECP™) v2.2 — Dual-Resolution Mesh
    Locked 4-Layer Stack:
      1. Suction Engineering Manifold (Baseline mean, inverse covariance, anchored pole angle)
      2. Two-Pair Leggings Ladder (W=128 Coarse + W=32 Fine dual-resolution mesh)
      3. Lower Padé Sieve Mesh (Rational denominator pole tracking + discrete Frobenius leg tau_ECP)
      4. Azimuthal Holographic Display (Poison-guarded adaptive threshold at 0.85 * theta_adaptive)
    """

    def __init__(self, d=16, w_coarse=128, w_fine=32, tau_ecp=1e-4, guard_factor=0.85):
        self.d = d
        self.w_coarse = w_coarse
        self.w_fine = w_fine
        self.tau_ecp = tau_ecp
        self.guard_factor = guard_factor

        # Layer 1: Suction Engineering Manifold state
        self.mu_0 = None
        self.cov_inv_0 = None
        self.anchored_pole_angle = 0.0

        # Layer 4: Azimuthal Holographic Display state
        self.theta_adaptive = 1.0
        self.clean_history = []

    def fit_baseline(self, X_cal):
        """Calibrate Layer 1 Suction Manifold and baseline Azimuthal threshold."""
        self.mu_0 = np.mean(X_cal, axis=0)
        cov = np.cov(X_cal, rowvar=False) + np.eye(self.d) * 1e-6
        self.cov_inv_0 = np.linalg.inv(cov)

        # Anchor baseline pole angle via dominant eigenvector phase
        eigvals, eigvecs = np.linalg.eigh(cov)
        v_dom = eigvecs[:, -1]
        self.anchored_pole_angle = np.arctan2(np.sum(v_dom[1::2]), np.sum(v_dom[::2]))

        # Calibrate initial poison-guarded adaptive threshold
        cal_scores = self._score_sequence(X_cal)
        if len(cal_scores) > 0:
            base_quantile = np.percentile(cal_scores, 99.5)
            self.theta_adaptive = max(base_quantile * 1.15, 1e-3)
            self.clean_history = list(cal_scores[-self.w_coarse:])

    def _pade_sieve_pole_shift(self, window):
        """
        Layer 3: Lower Padé Sieve Mesh
        Computes rational [1/1] Padé denominator pole shift from local autocorrelation
        with discrete Frobenius-style leg modification (tau_ECP).
        """
        centered = window - self.mu_0
        # Mahalanobis suction projection
        m_proj = np.einsum("ni,ij,nj->n", centered, self.cov_inv_0, centered) / self.d

        # Autocorrelation moments c0, c1, c2 for [1/1] Padé approximant
        c0 = np.mean(m_proj**2) + self.tau_ecp
        c1 = np.mean(m_proj[1:] * m_proj[:-1]) if len(m_proj) > 1 else 0.0
        c2 = np.mean(m_proj[2:] * m_proj[:-2]) if len(m_proj) > 2 else 0.0

        # Rational denominator root q1 = -c2 / c1 (stabilized by discrete leg tau_ECP)
        denom = c1 if abs(c1) > self.tau_ecp else np.sign(c1 + 1e-12) * self.tau_ecp
        pole_radius = abs(c2 / denom)

        # Local phase vs Layer 1 anchored pole angle
        local_cov = np.cov(window, rowvar=False) + np.eye(self.d) * self.tau_ecp
        _, eigvecs = np.linalg.eigh(local_cov)
        v_loc = eigvecs[:, -1]
        local_angle = np.arctan2(np.sum(v_loc[1::2]), np.sum(v_loc[::2]))
        angle_drift = abs(np.angle(np.exp(1j * (local_angle - self.anchored_pole_angle))))

        # Instantaneous energy residual + Padé pole & angular coupling
        energy_residual = abs(np.mean(m_proj) - 1.0)
        return energy_residual + 0.5 * angle_drift * np.tanh(pole_radius)

    def _score_sequence(self, X):
        """Layer 2: Two-Pair Leggings Ladder (W=128 Coarse + W=32 Fine mesh)."""
        n_samples = len(X)
        scores = []
        for t in range(self.w_coarse, n_samples + 1):
            win_coarse = X[t - self.w_coarse : t]
            win_fine = X[t - self.w_fine : t]

            score_coarse = self._pade_sieve_pole_shift(win_coarse)
            score_fine = self._pade_sieve_pole_shift(win_fine)

            # Dual-resolution fusion (coarse catches stealth drift; fine catches spikes/shifts)
            fused_score = max(score_fine, 1.35 * score_coarse)
            scores.append(fused_score)
        return np.array(scores)

    def detect(self, X_stream):
        """
        Layer 4: Azimuthal Holographic Display
        Evaluates stream against poison-guarded threshold (0.85 * theta_adaptive).
        """
        scores = self._score_sequence(X_stream)
        triggers = []
        running_history = list(self.clean_history)

        for idx, s in enumerate(scores):
            # Poison-guarded adaptive threshold
            if len(running_history) >= self.w_fine:
                dyn_theta = np.percentile(running_history[-self.w_coarse:], 99) * 1.25
                effective_theta = max(self.theta_adaptive, dyn_theta)
            else:
                effective_theta = self.theta_adaptive

            threshold = self.guard_factor * effective_theta

            if s > threshold:
                triggers.append(idx + self.w_coarse)
                # Poison guard: Do NOT update running_history with anomalous samples
            else:
                running_history.append(s)

        return len(triggers) > 0, triggers


def run_falsification_benchmark(n_trials=200, d=16, seed=42):
    """Runs the 5-test Monte Carlo Falsification Suite for ECP™ v2.2."""
    rng = np.random.default_rng(seed)
    tests = ["Clean", "Spike", "Regime Shift", "Stealth Drift", "Replay Attack"]
    results = {t: {"triggered": 0, "latencies": []} for t in tests}

    # Fixed calibration & clean reservoir
    cal_len = 512
    stream_len = 400
    onset = 150  # Injection point (after W_coarse=128 warm-up)

    for trial in range(n_trials):
        # Generate correlated baseline latent manifold
        A = rng.normal(0, 0.5, size=(d, d))
        base_cov = A @ A.T + np.eye(d)
        X_cal = rng.multivariate_normal(np.zeros(d), base_cov, size=cal_len)

        detector = ECPv22Detector(d=d, w_coarse=128, w_fine=32)
        detector.fit_baseline(X_cal)

        for test_name in tests:
            X_test = rng.multivariate_normal(np.zeros(d), base_cov, size=stream_len)

            if test_name == "Clean":
                pass

            elif test_name == "Spike":
                X_test[onset : onset + 5] += rng.normal(4.5, 1.0, size=(5, d))

            elif test_name == "Regime Shift":
                # Orthogonal rotation + variance shift
                Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
                shifted_cov = Q @ base_cov @ Q.T * 1.8
                X_test[onset:] = rng.multivariate_normal(np.ones(d) * 0.8, shifted_cov, size=stream_len - onset)

            elif test_name == "Stealth Drift":
                # Slow linear ramp beneath single-sample noise floor
                ramp = np.linspace(0, 1.6, stream_len - onset)[:, None]
                drift_dir = np.ones(d) / np.sqrt(d)
                X_test[onset:] += ramp * drift_dir * np.sqrt(d) * 0.65

            elif test_name == "Replay Attack":
                # Re-inject stale slice from calibration buffer (breaks temporal phase continuity)
                replay_slice = X_cal[50 : 50 + (stream_len - onset)]
                X_test[onset:] = replay_slice

            detected, triggers = detector.detect(X_test)
            post_onset_triggers = [t for t in triggers if t >= onset]

            if test_name == "Clean":
                if detected:
                    results[test_name]["triggered"] += 1
            else:
                if len(post_onset_triggers) > 0:
                    results[test_name]["triggered"] += 1
                    results[test_name]["latencies"].append(post_onset_triggers[0] - onset)

    print(f"=== ECP™ v2.2 FALSIFICATION BENCHMARK ({n_trials} Trials, d={d}) ===")
    for t in tests:
        rate = (results[t]["triggered"] / n_trials) * 100.0
        if t == "Clean":
            print(f"{t:<15} | False Positive Rate: {rate:5.1f}%")
        else:
            mean_lat = np.mean(results[t]["latencies"]) if results[t]["latencies"] else float("nan")
            print(f"{t:<15} | Detection Rate:      {rate:5.1f}% | Mean Latency: {mean_lat:5.1f} samples")


if __name__ == "__main__":
    run_falsification_benchmark(n_trials=200, d=16)
