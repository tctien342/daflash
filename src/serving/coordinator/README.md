# Specialized CPU request coordination

`image.rs` extends the coordinator with opt-in PNG count and generation. Both paths resolve the existing profile and validate the same decoded dimensions, token budget, and QFN template. Counting stops before projector execution or slot admission. Generation uses the isolated vision pool, verifies the plan against returned rows, then launches the ordinary single-row target loop with image inputs. A decode, timeout, or queue failure admits no text slot. See AUX-05 for caps and format support.
