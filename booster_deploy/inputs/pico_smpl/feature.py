"""PICO adapter which reuses exactly the training canonicalizer."""

from __future__ import annotations

from booster_deploy.types.pico_types import PicoBodyRawFrameNs

from .schema import PicoSmplFrame, raw_frame_to_input


def load_shared_motion():
    """Return the vendored canonicalizer module used by training."""

    import booster_deploy.smpl as shared_motion
    return shared_motion


class PicoSmplFeatureBuilder:
    """Use the fixed training skeleton; no deployment-side calibration record.

    A PICO-specific skeleton or an additional axis transform would change the
    trained input schema. Such changes must be made in the shared canonicalizer
    and retrained, never applied only during deployment.
    """

    def __init__(self, skeleton_file=None):
        self.canonicalizer = load_shared_motion().HumanCanonicalizer(skeleton_file)

    def convert(self, raw_frame: PicoBodyRawFrameNs) -> PicoSmplFrame:
        poses, recv_ns, source_ns = raw_frame_to_input(raw_frame)
        canonical = self.canonicalizer.from_pico_body_poses(poses)
        from dataclasses import replace
        canonical=replace(canonical,source_ids=raw_frame.source_ids,identity=raw_frame.identity)
        return PicoSmplFrame(int(raw_frame.seq), recv_ns, source_ns, canonical, raw_frame.source_ids,raw_frame.identity)


__all__ = ["PicoSmplFeatureBuilder"]
