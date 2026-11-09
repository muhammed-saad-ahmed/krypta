"""Readiness panel (Model Lab): hazard-model availability, dataset readiness, satellite provider health and
calibration status. Uses existing theme classes; every status is read from the real files/providers, never assumed."""
import streamlit as st

import config
from computer_vision import model_registry as mr
from evaluation import calibration as cal
from geospatial import provider_health as ph
from scripts import dataset_registry as dr

_PILL = {mr.NOT_TRAINED: "NOT TRAINED", mr.INVALID: "INVALID", mr.UNDOCUMENTED: "UNDOCUMENTED",
         mr.UNVALIDATED: "UNVALIDATED", mr.VALIDATED: "VALIDATED"}


def _row(label, value):
    st.markdown(f'<div class="kp-card kp-card-tight" style="display:flex;justify-content:space-between;align-items:center">'
                f'<span>{label}</span><span class="kp-pill">{value}</span></div>', unsafe_allow_html=True)


def render_readiness():
    with st.expander("Hazard model readiness"):
        info = mr.readiness()
        for cat, spec in mr.HAZARD_SPECS.items():
            r = info[cat]
            _row(f"{spec.description} ({', '.join(spec.classes)})", _PILL.get(r["status"], r["status"]))
            st.caption(r["limitation"])
        for u in info["_unassigned"]:
            st.warning(f"{u['model']}: {u['status']} - {u['limitation']}")
        st.caption(f"Drop weights plus a `<name>.card.json` model card into `{config.EDGE_MODEL_DIR}/`. "
                   "No model is ever reported as trained without both.")

    with st.expander("Dataset readiness"):
        mp = st.text_input("Manifest path (CSV or JSON)", value="data/manifest.csv", key="kp_manifest_path")
        if st.button("Validate dataset", key="kp_validate_dataset"):
            try:
                res = dr.ingest(mp)
            except (OSError, ValueError) as e:
                st.error(f"Could not read manifest: {e}")
            else:
                rep = dr.readiness_report(res["accepted"], res["rejected"])
                _row("Real accepted images", f"{rep['n_real']} / {rep['thresholds']['min_real_images']}")
                _row("Rejected rows", rep["n_rejected"])
                _row("Geographic leakage", "NONE" if rep["leakage"]["clean"] else "DETECTED")
                _row("Ready for training", "YES" if rep["ready_for_training"] else "NO")
                st.json({"origin_counts": rep["origin_counts"], "per_class_real": rep["per_class_real"],
                         "split_sizes": rep["split_sizes"], "checks": rep["checks"]})
                if res["rejected"]:
                    st.dataframe(res["rejected"])
        else:
            st.caption("No dataset validated yet. Synthetic and sample records are always excluded from splits and counts.")
        st.markdown("**Public sources (check each licence):**")
        for s in dr.PUBLIC_SOURCES:
            st.markdown(f"- {s['name']} - {s['use']} ({s['license']}). {s['note']}")

    with st.expander("Satellite provider health"):
        if st.button("Check provider connectivity", key="kp_probe_stac"):
            h = ph.probe_stac()
            _row("STAC endpoint", h["status"])
            st.json({k: h[k] for k in ("latency_s", "attempts", "stac_version", "error", "problems")})
            st.caption(h["note"])
        else:
            st.caption("Not probed. A healthy connection proves reachability only; each scene is validated separately "
                       "and anything failing validation is never shown as a live observation.")

    with st.expander("Fusion calibration status"):
        _row("Calibrated probabilities", "NOT AVAILABLE")
        st.caption("Evidence strength is an ordinal score. A probability is only reported after calibration on at least "
                   f"{cal.MIN_LABELLED} real, independently verified outcomes ({cal.MIN_POSITIVES} positive and "
                   f"{cal.MIN_NEGATIVES} negative). None are present in this repository.")
