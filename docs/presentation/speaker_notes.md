# Speaker notes — Temporal context for robust bipedal locomotion

## 1. Does a robot walk better with a short memory?

Hi everyone. Our project asks one question: if a walking robot can remember the last tenth of a second, does it cope better with things it cannot see, like a slippery floor or a push? We trained a Unitree G1 humanoid in simulation and ran a controlled experiment with five seeds per model. Spoiler: the answer is more interesting than yes.

## 2. A robot cannot see friction or a push — it can only feel their effects

A policy only sees its sensors. Floor friction and external pushes are hidden. But their effects show up over time: a foot slides, the body tilts faster than expected. So the hypothesis is that stacking the last five observation frames, a tenth of a second, lets the network infer what changed and react sooner. The research question: does this history make the policy more robust, compared with a fair baseline and a capacity control?

## 3. A full humanoid, trained with 8,192 robots in parallel

Quick context on the setup. Unitree G1, 29 joints, simulated in MuJoCo with the JAX backend, so 8,192 robots train in parallel on one GPU. We use PPO with an asymmetric actor-critic: the critic gets privileged state, but the actor, the part that would run on a real robot, only gets on-board sensors. The reward is built around a gait clock. Everything ran on one AWS A10G, about 70 GPU-hours.

## 4. A gated curriculum taught it to walk, then run

First we needed a base policy. We retrained a gated curriculum: a stage only passes when every evaluation test passes. S1 standing and walking passed at block 3, S2 multi-directional walking at block 7, and S3 running at block 5. The interesting part is S3: at first the robot just walked very fast. Flight time, both feet off the ground, went from 0.4 percent to 14 percent, so it genuinely learned to run. This S3 checkpoint is the starting point for the experiment.

## 5. Three models that differ only in their inputs

Here is the design. M1 is the baseline with its 106 inputs. M3 adds a 5-step history, 465 extra numbers. But a bigger input layer alone could change results, so M2 is a capacity control: the same 465 extra inputs, filled with random noise. If M3 beats M2, it is the information that helps, not the size. All three start from the same checkpoint with the new inputs set to zero weight, so they begin with identical behaviour. We verified that before training.

## 6. Train on random friction and pushes, test on harder cases

All three models get exactly the same fine-tuning: random foot friction between 0.3 and 1.2, a friction switch in half the episodes, and random pushes. The robot never observes the friction value. Then we test on four scenarios at three speeds. The slippery test uses friction 0.25, lower than anything in training, so it tests generalisation. Five seeds per model, fifteen runs in total, a hundred episodes per test cell.

## 7. Training under random friction and pushes is the big win

First finding, and the biggest effect: domain randomisation. Fine-tuning under random friction and pushes makes the policy far more robust. Walking on a floor more slippery than anything seen in training goes from 61 to 98 percent survival. Running on it goes from 7 to about 40 percent. After a hard side push, 54 to 77 percent. And this holds for all three models, with or without memory.

## 8. Same slippery floor, before and after robust fine-tuning

Here is what that looks like. Same floor, friction 0.25, same command. On the left the base policy; on the right after robust fine-tuning. Watch the feet: the fine-tuned policy takes shorter, more careful steps and keeps its footing.

## 9. With or without history, the bars look the same

Now the main comparison. Blue is M1 without history, orange is M2 with noise, green is M3 with history. Each dot is a seed. In every scenario, every speed, the blue and green bars overlap within their seed spread. The dashed lines show the base before fine-tuning: all three models clear it by a lot, which is finding one again.

## 10. A 5-step history gives no measurable gain

The numbers confirm it. M3 and M1 are within one standard deviation everywhere: survival, recovery time, and retention of old skills. So our hypothesis is not supported. The control tells us something too: M2, with noise inputs, is consistently a bit worse, and it is the only model that lost an old skill. Extra inputs are not free. That means M3 matching M1 is not nothing: the history carries enough signal to cancel that cost, just not enough to beat the baseline.

## 11. Same push, with and without memory

And here is the same push applied to M1 and M3 at the same moment. Both stumble and both recover in a similar way. That matches the numbers: memory does not change how the robot handles the push.

## 12. Why might memory not help here?

Why no gain? We have hypotheses, not proof. One: domain randomisation teaches a robust strategy that works on every floor, so there is little to gain from identifying the floor. Two: a tenth of a second may be too short to see a slip developing. Three: velocities and the previous action are already in the current input. Four: raw stacking is a weak way to use history, and we only fine-tuned for 98 million steps. Each of these is a concrete next experiment.

## 13. Limits and next experiments

Limits. We tested one history length with simple stacking and short fine-tuning. Our friction-switch test turned out too easy to separate the models. And it is all simulation. The natural next steps are longer histories, a learned encoder or recurrent policy, harder held-out perturbations, and imitation learning for the gait. On rigour: we used a fair start, a capacity control and five seeds, and we caught a bug in our own evaluation where random training pushes leaked into the test, and fixed it before scoring any fine-tuned model.

## 14. Train for the unexpected first. Memory alone did not make the robot more robust.

To sum up: training under random friction and pushes made the biggest difference. Adding a short memory, in this form, gave no measurable gain, and a fair control showed that extra inputs are not free. A negative result, but a clean one, and it points to clear next experiments. Thank you. We are happy to take questions, and we can show the keyboard demo.
