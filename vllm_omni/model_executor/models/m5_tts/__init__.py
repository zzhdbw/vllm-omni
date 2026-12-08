# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""M5-TTS model package.

Do not import model classes here: importing any submodule of this package
executes this file, and both the model registry and the pipeline registry import
submodules directly, so heavy imports would load as a side effect even though
nothing depends on these re-exports.
"""
