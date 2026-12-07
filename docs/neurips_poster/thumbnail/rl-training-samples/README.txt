DUALKV RL-TRAINING THUMBNAIL SAMPLES

Created November 2, 2026, on neurips2026_camera_ready.
Five independent image_gen variants using thumbnail v1 as the visual reference.
The original thumbnail and all poster variants are preserved.

01 Forward + backward: closest refinement; shared backward contributions.
02 Reward to policy update: reward badges, policy loss, backward return.
03 Two-pass technical view: separate forward and backward panels.
04 RL training loop: sampled responses enter forward/loss/backward workflow.
05 Shared gradient accumulation: backward contributions converge at a sum.

These are conceptual thumbnail illustrations, not literal computation graphs.
All explicitly say RL Training and show a backward cue. No measured results
or claims about accelerating response generation are included.
The prompts and original generated master paths are recorded alongside.
Output PNGs: ../../outputs/thumbnail/rl-training-samples/

Root visual review: checked all five for text spelling, composition, clipping,
and forward/backward distinction. Recommendation: 01 for clarity and continuity;
03 for a more technical explanation. Conference upload validation remains pending.

Sample 04 was refined in a sixth image_gen call to direct the update arrow
into a Policy tile rather than token inputs. See refinement-04.txt for the
final edit prompt. The final selected image is the refined version.
