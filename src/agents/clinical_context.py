"""Clinical Context Agent: first-class agent owning patient history and the ABCDE
Evolution (E) criterion.

This top-level agent normalizes patient-reported clinical context, assesses temporal
lesion evolution across historical image visits, and emits missing-information
questions. It never infers patient history from a single image. It is orchestrated
directly by the OrchestratorAgent alongside the Vision, Evidence, and Report agents.
"""
from __future__ import annotations
from typing import Any, Dict, List
from .state import ABCDEFeature, CaseState

class ClinicalContextAgent:
    name = "clinical_context"
    QUESTION_MAP = {"evolution": "Has the lesion changed in size, shape, color, elevation, or symptoms? If so, over what time period?"}

    def update(self, state: CaseState, supplied: Dict[str, Any] | None = None) -> CaseState:
        supplied = supplied or {}
        for key in ("evolution", "duration", "reported_size_change", "shape_change", "color_change", "symptoms", "history", "notes"):
            if key in supplied and supplied[key] is not None:
                if key == "evolution" and (state.historical_images or state.clinical_context.get("patient_history")) and isinstance(state.clinical_context.get("evolution"), dict):
                    state.clinical_context["reported_evolution"] = supplied[key]
                else:
                    state.clinical_context[key] = supplied[key]
        evolution = state.clinical_context.get("evolution")
        if evolution is None:
            state.abcde["E"] = ABCDEFeature("E", "unavailable", {}, limitation="Evolution cannot be determined from a single image; no history was supplied.")
            state.pending_clinical_questions = [{"field": "evolution", "question": self.QUESTION_MAP["evolution"]}]
            state.uncertainty.clinical_context = 0.0
            state.flags.append("Evolution (E) unavailable: patient history was not supplied.")
        elif isinstance(evolution, dict):
            ev_status = str(evolution.get("status", "unable_to_assess"))
            interval = (evolution.get("comparison") or {}).get("time_interval", "unknown")
            avail = "available" if ev_status != "unable_to_assess" else "unavailable"
            limitation = None if avail == "available" else ("; ".join(evolution.get("limitations") or []) or "Longitudinal comparison could not establish evolution.")
            state.abcde["E"] = ABCDEFeature(
                "E",
                avail,
                evolution,
                f"Longitudinal evolution ({ev_status.replace('_', ' ')}) assessed over timeline interval: {interval}.",
                limitation=limitation,
            )
            state.pending_clinical_questions = []
            state.uncertainty.clinical_context = float(evolution.get("confidence", 0.5) or 0.5)
        else:
            state.abcde["E"] = ABCDEFeature("E", "available", {"reported_history": evolution}, "Patient-reported evolution recorded; it is not inferred from the image.")
            state.pending_clinical_questions = []
            state.uncertainty.clinical_context = 0.8
        state.record(self.name, "request_clinical_context", "updated", "missing_information", {"pending_fields": [q["field"] for q in state.pending_clinical_questions]}, tool=True)
        return state

    def missing_information(self, state: CaseState) -> List[Dict[str, str]]:
        return list(state.pending_clinical_questions)

    def assess_evolution(
        self,
        image_paths: List[str],
        timestamps: List[str | None] | None = None,
        config: Dict[str, Any] | None = None,
        timeline_entries: List[Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        """Evaluate the Evolution (E) factor across historical images, visit timeline, and measurements."""
        import logging
        logger = logging.getLogger(__name__)

        timestamps = list(timestamps) if timestamps is not None else [None] * len(image_paths)
        if len(timestamps) < len(image_paths):
            timestamps.extend([None] * (len(image_paths) - len(timestamps)))

        # Dated images are chronological; undated images have no assumed position in time.
        paired = list(zip(image_paths, timestamps[:len(image_paths)]))
        parsed_count = sum(1 for _, ts in paired if self._parse_timestamp(ts) is not None)
        if parsed_count >= 2:
            paired.sort(key=lambda item: (
                1 if self._parse_timestamp(item[1]) is None else 0,
                self._parse_timestamp(item[1]).timestamp() if self._parse_timestamp(item[1]) is not None else 0.0,
            ))
            image_paths = [p for p, _ in paired]
            timestamps = [ts for _, ts in paired]

        timeline = self._compute_timeline_metrics(timestamps, timeline_entries)
        time_interval = timeline["time_interval"]

        def with_basis(result, method):
            comparison = result.setdefault("comparison", {})
            comparison["method"] = method
            comparison.setdefault("_image_paths", list(image_paths))
            comparison["_image_timestamps"] = {
                path: timestamp for path, timestamp in zip(image_paths, timestamps)
            }
            comparison["timeline_complete"] = all(self._parse_timestamp(ts) is not None for ts in timestamps)
            if any(self._parse_timestamp(ts) is None for ts in timestamps):
                result.setdefault("limitations", []).append(
                    "Some image timelines were skipped. These images contribute to visual comparison, "
                    "but their chronological order and elapsed time are unknown. "
                    "Any displayed time interval applies only to dated images and measurements."
                )
            return result

        if len(image_paths) < 2:
            if timeline["diameter_progression"] is not None:
                return with_basis(self._assess_from_diameter_timeline(timeline, len(image_paths)), "diameter_timeline")
            return with_basis({
                "status": "unable_to_assess",
                "confidence": 0.0,
                "observations": ["Only one image was provided; temporal comparison is not possible."],
                "changes": {
                    "size": "Not assessed", "shape": "Not assessed", "color": "Not assessed",
                    "structure": "Not assessed", "other": "Not assessed"
                },
                "comparison": {
                    "images_compared": len(image_paths),
                    "time_interval": time_interval,
                    "same_lesion_confidence": 0.0
                },
                "limitations": ["A minimum of two images from different time points is required."]
            }, "insufficient_images")

        cfg = config or {}
        mode = cfg.get("mode", "template")
        llm_mode = (mode == "llm")

        if llm_mode:
            try:
                result = self._assess_with_llm(image_paths, timeline, cfg)
                return with_basis(self._integrate_timeline_into_result(result, timeline), "visual_llm")
            except Exception as exc:
                logger.warning("LLM evolution assessment failed (%s); falling back to heuristic.", type(exc).__name__)

        result = self._assess_heuristic(image_paths, time_interval)
        return with_basis(self._integrate_timeline_into_result(result, timeline), "visual_heuristic")
        
    def _assess_with_llm(self, image_paths: List[str], timeline: Dict[str, Any], config: Dict[str, Any]) -> Dict[str, Any]:
        import os
        import json
        import re
        from .llm_client import create_gemini_client
        from PIL import Image

        time_interval = timeline["time_interval"]
        visit_labels = timeline.get("visit_summaries", [])
        progression = timeline.get("diameter_progression")
        
        api_key = os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY environment variable is not set.")
            
        client = create_gemini_client(
            api_key, timeout_seconds=config.get("request_timeout_seconds", 30.0)
        )
        model_name = config.get("model") or os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")

        timeline_summary = ""
        if visit_labels:
            timeline_summary += "\nRecorded visit timeline:\n" + "\n".join(f"  - {line}" for line in visit_labels)
        if progression:
            timeline_summary += f"\nMeasured diameter trend: {progression['summary']}"

        parts = [
            ("You are a dermatology AI assistant specialising in temporal lesion analysis.\n"
             "You will be shown skin lesion images for comparison. Dates may be known or explicitly skipped. "
             f"(estimated time interval: {time_interval}).{timeline_summary}\n\n"
             "Compare every pair of images and evaluate the Evolution (E) criterion of ABCDE in the context of the timeline.\n\n"
             "Assess the following changes:\n"
             "  - Size/diameter change\n"
             "  - Shape or border changes\n"
             "  - Color changes or new color regions\n"
             "  - Structural/pattern changes\n"
             "  - Asymmetry changes\n"
             "  - New surrounding features\n\n"
             "IMPORTANT CONSTRAINTS:\n"
             "  * Do NOT diagnose melanoma solely from evolution.\n"
             "  * Do NOT infer change from lighting, camera angle, zoom, focus, or image quality differences.\n"
             "  * Undated images have unknown chronological order; do not call them earliest or latest, or assume they are from different time points.\n"
             "  * If images look like different lesions or views, report same_lesion_confidence < 0.4.\n"
             "  * If temporal differences cannot be reliably assessed, use status: unable_to_assess.\n\n"
             "Respond ONLY with valid JSON in EXACTLY this structure:\n"
             "{\n"
             '  "evolution": {\n'
             '    "status": "no_significant_evolution | possible_evolution | clear_evolution | unable_to_assess",\n'
             '    "confidence": <0.0-1.0>,\n'
             '    "observations": ["..."],\n'
             '    "changes": {\n'
             '      "size": "...",\n'
             '      "shape": "...",\n'
             '      "color": "...",\n'
             '      "structure": "...",\n'
             '      "other": "..."\n'
             "    },\n"
             '    "comparison": {\n'
             f'      "images_compared": {len(image_paths)},\n'
             '      "time_interval": "...",\n'
             '      "same_lesion_confidence": <0.0-1.0>\n'
             "    },\n"
             '    "limitations": ["..."]\n'
             "  }\n"
             "}")
        ]
        
        image_ts = timeline.get("image_timestamps", [])
        for idx, path in enumerate(image_paths):
            label = f"Dated image {idx + 1}" if idx < len(image_ts) and image_ts[idx] else f"Undated image {idx + 1} (timeline skipped)"
            ts_tag = f" ({image_ts[idx]})" if idx < len(image_ts) and image_ts[idx] else ""
            parts.append(f"\n[{label}{ts_tag}]")
            with Image.open(path) as img:
                parts.append(img.copy())
                
        try:
            response = client.models.generate_content(model=model_name, contents=parts)
        finally:
            client.close()
        text = re.sub(r"```(?:json)?", "", response.text).strip()
        
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            data = json.loads(match.group()) if match else {}
            
        ev = data.get("evolution", {})
        status = ev.get("status", "unable_to_assess")
        if status not in ("no_significant_evolution", "possible_evolution", "clear_evolution", "unable_to_assess"):
            status = "unable_to_assess"
            
        changes = ev.get("changes", {})
        comparison = ev.get("comparison", {})
        
        return {
            "status": status,
            "confidence": float(ev.get("confidence", 0.0)),
            "observations": list(ev.get("observations", [])),
            "changes": {
                "size": changes.get("size", "Not assessed"),
                "shape": changes.get("shape", "Not assessed"),
                "color": changes.get("color", "Not assessed"),
                "structure": changes.get("structure", "Not assessed"),
                "other": changes.get("other", "Not assessed"),
            },
            "comparison": {
                "images_compared": len(image_paths),
                "time_interval": str(comparison.get("time_interval", time_interval)),
                "same_lesion_confidence": float(comparison.get("same_lesion_confidence", 0.0)),
            },
            "limitations": list(ev.get("limitations", [])),
        }

    def _assess_heuristic(self, image_paths: List[str], time_interval: str) -> Dict[str, Any]:
        try:
            import numpy as np
            from PIL import Image
        except ImportError:
            return {
                "status": "unable_to_assess", "confidence": 0.0,
                "observations": ["Required image libraries are not available for heuristic comparison."],
                "changes": {"size": "Not assessed", "shape": "Not assessed", "color": "Not assessed", "structure": "Not assessed", "other": "Not assessed"},
                "comparison": {"images_compared": 0, "time_interval": time_interval, "same_lesion_confidence": 0.0, "_image_paths": []},
                "limitations": ["PIL/numpy not importable; heuristic assessment unavailable."]
            }
            
        target_size = (256, 256)
        arrays = []
        loaded_paths = []
        load_errors = []
        
        for path in image_paths:
            try:
                with Image.open(path) as img:
                    gray = img.convert("L").resize(target_size, Image.LANCZOS)
                    arrays.append(np.asarray(gray, dtype=float))
                    loaded_paths.append(path)
            except Exception as exc:
                from pathlib import Path
                load_errors.append(f"{Path(path).name}: {type(exc).__name__}")
                
        if len(arrays) < 2:
            return {
                "status": "unable_to_assess", "confidence": 0.0,
                "observations": ["One or more images could not be loaded for comparison."],
                "changes": {"size": "Not assessed", "shape": "Not assessed", "color": "Not assessed", "structure": "Not assessed", "other": "Not assessed"},
                "comparison": {"images_compared": len(loaded_paths), "time_interval": time_interval, "same_lesion_confidence": 0.0, "_image_paths": loaded_paths},
                "limitations": ["Image load failures prevented heuristic comparison."] + load_errors
            }
            
        diffs = []
        for i in range(len(arrays) - 1):
            mae = float(np.mean(np.abs(arrays[i] - arrays[i + 1])))
            diffs.append(mae)
            
        max_diff = max(diffs)
        mean_diff = sum(diffs) / len(diffs)
        
        limitations = [
            "Heuristic comparison cannot distinguish genuine lesion change from lighting, zoom, angle, or focus differences.",
            "LLM-based comparison (config: mode=llm) is recommended for reliable evolution assessment."
        ]
        if load_errors:
            limitations.append(f"Image load warnings: {'; '.join(load_errors)}")
            
        if max_diff > 40:
            return {
                "status": "unable_to_assess", "confidence": 0.3,
                "observations": [f"Pixel-level difference between images is very large (mean absolute error: {mean_diff:.1f}/255)."],
                "changes": {"size": "Not assessed", "shape": "Not assessed", "color": "Not assessed", "structure": "Not assessed", "other": "Not assessed"},
                "comparison": {"images_compared": len(loaded_paths), "time_interval": time_interval, "same_lesion_confidence": max(0.0, 1.0 - max_diff / 255.0), "_image_paths": loaded_paths},
                "limitations": limitations
            }
            
        if mean_diff < 8:
            return {
                "status": "no_significant_evolution", "confidence": 0.45,
                "observations": [f"Low pixel-level difference between images (mean absolute error: {mean_diff:.1f}/255)."],
                "changes": {"size": "No substantial size change detected at pixel level.", "shape": "No substantial shape change detected at pixel level.", "color": "No substantial color change detected at pixel level.", "structure": "Heuristic method cannot reliably assess structural changes.", "other": "Not assessed"},
                "comparison": {"images_compared": len(loaded_paths), "time_interval": time_interval, "same_lesion_confidence": min(1.0, max(0.0, 1.0 - mean_diff / 80.0)), "_image_paths": loaded_paths},
                "limitations": limitations
            }
            
        return {
            "status": "possible_evolution", "confidence": 0.35,
            "observations": [f"Moderate pixel-level difference between images (mean absolute error: {mean_diff:.1f}/255)."],
            "changes": {"size": "Possible change", "shape": "Possible change", "color": "Possible change", "structure": "Heuristic method cannot reliably assess structural changes.", "other": "Not assessed"},
            "comparison": {"images_compared": len(loaded_paths), "time_interval": time_interval, "same_lesion_confidence": min(1.0, max(0.0, 1.0 - mean_diff / 120.0)), "_image_paths": loaded_paths},
            "limitations": limitations
        }

    @staticmethod
    def _parse_timestamp(ts: Any):
        from datetime import datetime, timezone
        if isinstance(ts, datetime):
            return ts if ts.tzinfo is not None else ts.replace(tzinfo=timezone.utc)
        if not isinstance(ts, str) or not ts.strip():
            return None
        cleaned = ts.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(cleaned)
            return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            pass
        for fmt in ("%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
            try:
                dt = datetime.strptime(ts.strip(), fmt)
                return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
            except ValueError:
                continue
        return None

    @classmethod
    def _format_elapsed_days(cls, elapsed_days: float) -> str:
        days = int(round(elapsed_days))
        if days <= 0:
            return "same day"
        if days < 7:
            return f"{days} day(s)"
        if days < 30:
            return f"~{days // 7} week(s)"
        if days < 365:
            return f"~{days // 30} month(s)"
        return f"~{days // 365} year(s)"

    @classmethod
    def _compute_time_interval(cls, timestamps: List[str | None]) -> str:
        parsed = [dt for dt in (cls._parse_timestamp(ts) for ts in timestamps) if dt is not None]
        if len(parsed) < 2:
            return "unknown"
        parsed.sort()
        elapsed_days = max(0.0, (parsed[-1] - parsed[0]).total_seconds() / 86400.0)
        return cls._format_elapsed_days(elapsed_days)

    @classmethod
    def _compute_timeline_metrics(
        cls,
        timestamps: List[str | None],
        timeline_entries: List[Dict[str, Any]] | None = None,
    ) -> Dict[str, Any]:
        entries = list(timeline_entries or [])
        all_ts = list(timestamps) + [entry.get("timestamp") for entry in entries if isinstance(entry, dict)]
        parsed = sorted([dt for dt in (cls._parse_timestamp(ts) for ts in all_ts) if dt is not None])
        elapsed_days = max(0.0, (parsed[-1] - parsed[0]).total_seconds() / 86400.0) if len(parsed) >= 2 else None
        time_interval = cls._format_elapsed_days(elapsed_days) if elapsed_days is not None else "unknown"

        diameter_points = []
        visit_summaries = []
        for idx, entry in enumerate(entries):
            if not isinstance(entry, dict):
                continue
            dt = cls._parse_timestamp(entry.get("timestamp"))
            date_str = dt.strftime("%Y-%m-%d") if dt else f"Visit {idx + 1}"
            d_raw = entry.get("doctor_diameter_mm") if entry.get("doctor_diameter_mm") is not None else entry.get("diameter_mm")
            try:
                d_val = float(d_raw) if d_raw is not None and float(d_raw) > 0 else None
            except (TypeError, ValueError):
                d_val = None
            source = "clinician" if entry.get("doctor_diameter_mm") else ("calibrated" if d_val is not None else None)
            line = f"{date_str}"
            if d_val is not None:
                line += f": {d_val:.1f} mm ({source})"
                diameter_points.append((dt.timestamp() if dt else float(idx), dt, d_val))
            if entry.get("prediction"):
                line += f" — {entry['prediction']}"
            visit_summaries.append(line)

        progression = None
        if len(diameter_points) >= 2:
            diameter_points.sort(key=lambda item: item[0])
            first_dt, first_d = diameter_points[0][1], diameter_points[0][2]
            last_dt, last_d = diameter_points[-1][1], diameter_points[-1][2]
            delta_mm = last_d - first_d
            pct_change = (delta_mm / first_d) * 100.0 if first_d > 0 else 0.0
            span_days = elapsed_days
            if first_dt is not None and last_dt is not None:
                span_days = max(0.0, (last_dt - first_dt).total_seconds() / 86400.0)
            rate_per_month = (delta_mm / span_days) * 30.0 if (span_days is not None and span_days >= 1.0) else None

            if delta_mm >= 1.0 or pct_change >= 20.0 or (rate_per_month is not None and rate_per_month >= 0.5 and delta_mm >= 0.5):
                trend = "clear_increase"
            elif delta_mm >= 0.5 or pct_change >= 10.0:
                trend = "moderate_increase"
            elif abs(delta_mm) < 0.5 and abs(pct_change) < 10.0:
                trend = "stable"
            else:
                trend = "decrease"

            summary = f"Measured diameter changed from {first_d:.1f} mm to {last_d:.1f} mm ({delta_mm:+.1f} mm, {pct_change:+.1f}%)"
            if time_interval != "unknown":
                summary += f" over {time_interval}"
            if rate_per_month is not None:
                summary += f" ({rate_per_month:+.2f} mm/month)"
            summary += "."
            progression = {
                "first_mm": round(first_d, 2),
                "latest_mm": round(last_d, 2),
                "delta_mm": round(delta_mm, 2),
                "pct_change": round(pct_change, 1),
                "rate_mm_per_month": round(rate_per_month, 2) if rate_per_month is not None else None,
                "trend": trend,
                "summary": summary,
            }

        return {
            "time_interval": time_interval,
            "elapsed_days": elapsed_days,
            "image_timestamps": timestamps,
            "visit_summaries": visit_summaries,
            "diameter_progression": progression,
        }

    @classmethod
    def _assess_from_diameter_timeline(cls, timeline: Dict[str, Any], image_count: int) -> Dict[str, Any]:
        prog = timeline["diameter_progression"]
        elapsed_days = timeline.get("elapsed_days")
        trend = prog["trend"]
        if trend == "clear_increase":
            status, conf = "clear_evolution", 0.78 if (elapsed_days and elapsed_days >= 7) else 0.65
        elif trend == "moderate_increase":
            status, conf = "possible_evolution", 0.62 if (elapsed_days and elapsed_days >= 7) else 0.5
        elif trend == "stable":
            status, conf = "no_significant_evolution", 0.72 if (elapsed_days and elapsed_days >= 30) else 0.55
        else:
            status, conf = "possible_evolution", 0.5
        return {
            "status": status,
            "confidence": round(conf, 2),
            "observations": [prog["summary"]],
            "changes": {
                "size": prog["summary"],
                "shape": "Not assessed (only single image file available for visual diff)",
                "color": "Not assessed (only single image file available for visual diff)",
                "structure": "Not assessed (only single image file available for visual diff)",
                "other": "Timeline diameter-based assessment",
            },
            "comparison": {
                "images_compared": image_count,
                "time_interval": timeline["time_interval"],
                "same_lesion_confidence": 0.7,
            },
            "limitations": ["Visual comparison across multiple image files was unavailable; Evolution (E) derived from longitudinal visit timeline and recorded diameter measurements."],
        }

    @classmethod
    def _integrate_timeline_into_result(cls, result: Dict[str, Any], timeline: Dict[str, Any]) -> Dict[str, Any]:
        comp = result.setdefault("comparison", {})
        time_interval = timeline.get("time_interval", "unknown")
        if not comp.get("time_interval") or comp.get("time_interval") in ("unknown", "..."):
            comp["time_interval"] = time_interval

        same_lesion_conf = float(comp.get("same_lesion_confidence", 0.5) or 0.0)
        elapsed_days = timeline.get("elapsed_days")
        prog = timeline.get("diameter_progression")
        observations = list(result.get("observations") or [])
        limitations = list(result.get("limitations") or [])
        changes = dict(result.get("changes") or {})
        status = result.get("status", "unable_to_assess")
        confidence = float(result.get("confidence", 0.0) or 0.0)

        # Incorporate longitudinal physical measurements if lesions match or confidence isn't rejected
        if prog is not None and same_lesion_conf >= 0.4:
            if prog["summary"] not in observations:
                observations.append(prog["summary"])
            changes["size"] = prog["summary"]
            if prog["trend"] == "clear_increase":
                status = "clear_evolution"
                confidence = max(confidence, 0.78 if (elapsed_days and elapsed_days >= 7) else 0.68)
            elif prog["trend"] == "moderate_increase" and status in ("no_significant_evolution", "unable_to_assess"):
                status = "possible_evolution"
                confidence = max(confidence, 0.58)
            elif prog["trend"] == "stable" and status == "no_significant_evolution" and elapsed_days and elapsed_days >= 30:
                confidence = max(confidence, 0.65)

        if elapsed_days is not None:
            if elapsed_days < 1.0:
                note = "Short imaging interval (same day); longitudinal biological progression requires a longer follow-up window."
                if note not in limitations:
                    limitations.append(note)
                if prog is None or prog["trend"] not in ("clear_increase",):
                    confidence = round(confidence * 0.8, 2)
            elif elapsed_days >= 14.0:
                timeline_note = f"Timeline interval spans {time_interval} ({int(round(elapsed_days))} days)."
                if not any(time_interval in obs for obs in observations):
                    observations.append(timeline_note)
                if status in ("clear_evolution", "possible_evolution", "no_significant_evolution"):
                    confidence = round(min(0.95, confidence + 0.1), 2)

        result["status"] = status
        result["confidence"] = round(float(confidence), 2)
        result["observations"] = observations
        result["changes"] = changes
        result["limitations"] = limitations
        return result

# Backward-compatibility alias: earlier revisions folded this agent into the Evidence
# Agent as "ClinicalContextHandler". Kept so existing imports keep working.
ClinicalContextHandler = ClinicalContextAgent
__all__ = ["ClinicalContextAgent", "ClinicalContextHandler"]
