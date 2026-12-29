"""Train and test the BatVision audio-only U-Net on BatVision V2.

The model, data loader and metrics are imported unchanged from the authors' code:
Brunetto et al., "The Audio-Visual BatVision Dataset for Research on Sight and Sound" (IROS 2023),
https://github.com/AmandineBtto/Batvision-Dataset (CC BY-SA 4.0).

What this script adds:
  * a checkpoint every epoch (model + optimizer), so training can resume after a Kaggle timeout
  * --channels both / left / right, for the one ear vs two ears question
  * --overfit N, a quick test that trains and scores on the same N samples
  * --shuffle_audio at test time: each test sample hears audio recorded in a different location
  * --holdout LOCATION: the unseen room test. That location is left out of training and validation,
    and the model is scored only on it (its test rows, and all its rows)
  * best.pt: weights from the epoch with the best validation d1 (test data never used to choose)
  * a no-audio dummy score on the same test set, with the same scoring
  * --mirror_aug: training augmentation, a mirrored room = swapped ears + depth map flipped left-right
  * --init: start from other weights, e.g. a model trained on BatVision V1 (Berkeley)
  * --loss log: L1 on log depth, so far surfaces count as much as near ones in relative terms
  * --add_bv1: joint training, Paris plus Berkeley converted to the Paris format (aligned audio timing,
    same audio length and spectrogram, depth in metres with the Paris scale; Berkeley pixels at its 12 m cap are ignored)
  * --grad_w W: add W x an edge loss: masked L1 between the spatial gradients of predicted and true depth,
    at 4 scales (every 1, 2, 4, 8 pixels), to fight the blur at object outlines (gradient matching as in MegaDepth)
  * --feats: audio input. mag = authors' magnitude spectrogram (default); logmag = log magnitude, standardised
    (weak late echoes from far walls are no longer tiny next to the direct sound); logmag_ipd = logmag plus
    2 channels of interaural phase difference (cos and sin), which carry the left/right time difference
    sonar = the usual sonar / ultrasound receive chain, still 2 channels: time zero (each ear shifted so the direct
    sound arrives at the same sample), pulse compression (divide out the chirp, estimated from the training recordings,
    so a 3 ms chirp becomes a sharp click), log spectrogram, then every time-frequency bin standardised over the
    training set (removes what is the same in every recording and brings weak late echoes to the same scale)
  * --line_up: every recording is shifted so that the direct sound (speaker straight to the ears) starts at the same moment.
    Needed if the recorder does not always start at the same time (listen_bv2.py measures that)
  * --views 30,8: next to the authors' spectrogram of 30 m a close-up of the first 8 m, 4 times finer in time. Nearly all pixels
    are nearer than 8 m, but in the authors' picture they share a quarter of the columns
  * --delay M: one more picture, for the first M metres: which delay between the ears fits best at every moment (left or right)
  * --click 64: undo the chirp before that, so that every echo is a short click and the echoes of two walls no longer overlap
  * --log: log loudness, standardised, for the options above
  * --gain P: loudness times distance to the power P, so that echoes from far away are not lost next to the near ones
  * --root: square root of the loudness, so that weak echoes count more next to strong ones
  * --beam: add a layer that puts every echo back to the places it can have come from, as sonar and ultrasound machines do
    (Beam in echo_model.py). In a U-Net nothing says which moment of the sound belongs to which distance, it has to be learned
    from few rooms; here the geometry says it. Its odds are multiplied with those of the U-Net. Needs --bins
  * --walls N: the layer also knows that smooth walls are mirrors: their echo comes from the point nearest to the ears, not from the
    place we look at. N numbers for each direction that a wall can face (every 30 degrees, --wall_step), and for floor and ceiling
  * --outline N: the layer first works out which walls are there, all around, also behind the robot, and only then draws the picture:
    every ray of the camera ends at the first wall, floor or ceiling that it meets (Outline in echo_model.py). N numbers per direction
  * --beam_size F: a bigger layer, F times as many numbers everywhere inside it
  * --whole N: the layer also hears how the recording sounds as a whole, in N numbers: a corridor sounds unlike an office
  * --average_room: the first guess of the layer is the average training room, and the sound corrects it
  * --drop P: training leaves out this share of the numbers per place at random, so the layer can't rely on any single one of them
  * --before_after, --bands 32, --picture, --deeper 2, --find_ears, --edges, --all_moments, --along_ray, --smooth 5, --corners: more ideas
    for the layer, see Beam and Edges in echo_model.py
  * --decay D: pull the weights of the layer towards zero, so that it does not learn single rooms by heart
  * --against_average: every pitch and moment of the sound pictures is compared with its average over the training recordings, so what is
    always there (loudspeaker, robot, floor next to it) goes away. Radar machines call this removing the static clutter
  * --one_ear P: training augmentation, one ear hears nothing in this share of the recordings
  * --faster: normally the layer forgets its steps in between and works them out again for the gradients, to save memory. This keeps them
  * --colour DB: training augmentation, other walls swallow other pitches. The loudness changes along a smooth random curve over the
    pitches, by about so many dB, the same for both ears
  * --cache: load and process the Paris data once and keep it in memory (same numbers, less waiting for the disk)
  * --fresh, --share DIR, --epoch_size N: for tens of thousands of recordings. Only the sound and the depth maps are kept, in files that
    all runs share, and the pictures are made on the graphics card; validation after every N recordings instead of after all of them
  * batches are reshuffled every epoch. Runs before 2026-12-22 reused the same batches in every epoch by mistake;
    --fixed_batches repeats that
  * --ema D: score and keep an exponential moving average of the weights (decay D per step), smoother than any one epoch
  * --average D: at the end also try the average of the weights over the end of the training (step t counts t ** D times). If it is
    better than the best epoch on the validation recordings, it is the one that is saved. Averages often hold up better in new places
    (Cha et al., SWAD, NeurIPS 2021)
  * --cosine: learning rate falls along a cosine curve to 1% of --lr by the last epoch. --cosine_time: by the end of --max_minutes
  * --arch NAME: replace the authors' U-Net by a U-Net with an ImageNet-pretrained encoder
    (segmentation_models_pytorch, e.g. resnet34); same sigmoid output on depth / max depth
  * --freq_mask F: training augmentation, blank a random band of up to F of the 256 frequency rows (SpecAugment style)
  * --bins K: predict odds for K distances per pixel instead of one depth (odds.py). The map is then the likeliest
    distance; the average and the median of the same odds are scored too, and the no-audio dummy gets the same treatment
  * --ask: every tile of the picture looks for its answer anywhere in the sound, instead of skip connections that copy the
    spectrogram's layout into the depth map (echo_model.py). Needs --arch and --bins
  * --input photo (or depth): train the same network on the camera photo (or on the true depth map itself), to be a teacher
  * --teacher RUN: learn from the camera. The echo network's inner code is pulled towards the code a finished photo network has
    for the same moment, and it starts from that network's decoder. Photos are used in training only
    With --beam: what the sonar layer knows about every tile is pulled towards that code (--match_w)
  * --teacher_odds W: a share W of the training goal are the photo network's own odds instead of the true depth map. They say how sure
    one can be at all, and they have no holes (knowledge distillation, Hinton et al. 2015)
  * --context N: also hear up to N earlier echoes of the same room and the same split (at most --context_s seconds before). In Berkeley
    (berkeley_rooms.py) one second stands for one step of the walk: --context 1 --context_s 1.5 = also the recording just before.
    This is an easier task than the paper's, so report it apart. The test is also scored with the earlier echoes taken away
  * --remember 0,0.12,0.25,0.4,0.55 (with --context and --outline): every wall is also looked up in the earlier echoes, at the distance that it must have had back
    then. A wall ahead comes nearer when the robot moves on, one behind goes away. How far the robot moves between two recordings is not known, so
    this is done for several movements (metres ahead per recording). --remember_turns=-8,0,8: also for turns, in degrees per recording.
    --vote: every movement gets its own map of the walls, and all walls together vote for one of them
  * --stretch S: training augmentation, half of the rooms become up to S times bigger or smaller: echoes arrive later or
    earlier by a factor, distances grow or shrink by the same factor
  * --mixup A: training augmentation, blend pairs of recordings and train on both answers (needs --bins)
  * --two_rooms P: training augmentation, new rooms out of old ones. Sound adds up, so with chance P another recording of the batch is laid
    over this one (its direct sound taken out first). That sounds like a room with the walls and the furniture of both, and the camera
    would see whatever is nearer (needs --fresh)
  * --time_mask T: training augmentation, blank a random stretch of up to T of the 256 time columns (SpecAugment style)
  * --skip_holes N: training, leave out the pixels up to N pixels from a hole in the depth map. The maps were shrunk to 256 x 256, and
    next to a hole that mixes the true distance with 0, so these pixels teach distances that are too short
  * --label_sd S: how wide the soft label around the true distance is, in bins (--bins 64: 1 bin = 8% of the distance)
  * --adapt: one more test score, after the network has listened to the new place: the mean and spread in every batch norm layer
    are measured again on the sounds of the test recordings (Li et al. 2016, "Revisiting Batch Normalization For Practical Domain
    Adaptation"). No depth map is used, but the papers' models did not get to do this, so report it apart
  * --amp: mixed precision (16 bit numbers where that is safe), trains faster and needs less GPU memory
  * --tta: also score the average of the normal and the mirrored prediction
  * --save_preds: save best-epoch test predictions, for seed ensembles (ensemble_bv2.py, compare_bv2.py). With --bins the
    odds are saved too, and with --tta also the odds averaged with the mirrored prediction (*_odds_mirror.npy)

Examples (run in a Kaggle notebook cell, prefix with !):
  python train_bv2.py --overfit 10 --epochs 100 --batch_size 10 --out runs/overfit10
  python train_bv2.py --out runs/both_seed0
  python train_bv2.py --out runs/both_seed0 --test_only --shuffle_audio
  python train_bv2.py --holdout Attic --epochs 60 --out runs/holdout/Attic
"""
import argparse
import contextlib
import json
import os
import random
import sys
import time
import warnings
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import DataLoader, Subset

p = argparse.ArgumentParser()
p.add_argument("--authors_code", default="/kaggle/working/Batvision-Dataset/UNetSoundOnly")
p.add_argument("--data", default="/kaggle/working/data/BatvisionV2")
p.add_argument("--out", default="/kaggle/working/runs/both_seed0")
p.add_argument("--epochs", type=int, default=80)
p.add_argument("--batch_size", type=int, default=256)
p.add_argument("--lr", type=float, default=0.002)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--channels", default="both", choices=["both", "left", "right"])
p.add_argument("--overfit", type=int, default=0, help="train and score on this many train samples only")
p.add_argument("--workers", type=int, default=4)
p.add_argument("--test_only", action="store_true", help="skip training, score the saved model on test")
p.add_argument("--dataset", default="bv2", choices=["bv2", "bv1"], help="bv1 = BatVision V1 (Berkeley), authors' BV1 settings: max depth 12 m, full audio clip")
p.add_argument("--max_depth", type=float, default=0, help="distances end here, farther pixels count as this far (0 = 30 m, or 12 m with --dataset bv1)")
p.add_argument("--max_minutes", type=float, default=0, help="stop training after the epoch that passes this many minutes (0 = no limit)")
p.add_argument("--patience", type=int, default=0, help="stop training when validation d1 has not improved for this many epochs (0 = off)")
p.add_argument("--holdout", default="", help="location left out of training and validation, used only for testing")
p.add_argument("--mirror_aug", action="store_true", help="training: with prob 0.5 swap left/right audio and flip the depth map left-right (both ears only)")
p.add_argument("--loss", default="l1", choices=["l1", "log"], help="l1 = authors' masked L1 on depth; log = masked L1 on log depth (relative error, matches d1)")
p.add_argument("--grad_w", type=float, default=0.0, help="weight of the multi-scale gradient (edge) loss added to the depth loss (0 = off)")
p.add_argument("--feats", default="mag", choices=["mag", "logmag", "logmag_ipd", "sonar"], help="audio input features (Paris only); mag = authors' spectrogram")
p.add_argument("--line_up", action="store_true", help="shift every recording so that the direct sound starts at the same moment (sound.py)")
p.add_argument("--views", default="30", help="spectrograms to use, by range in metres: 30 = the authors', 30,8 = also a close-up of the first 8 m (sound.py)")
p.add_argument("--delay", type=float, default=0, help="add a picture of the delay between the ears for the first so many metres (0 = off, sound.py)")
p.add_argument("--click", type=int, default=0, help="with --delay and --line_up: undo the chirp first, so that every echo is a short click, and compare the ears over so many samples, e.g. 64 (0 = off: chirps, 192 samples)")
p.add_argument("--meet", type=float, default=0, help="with --beam and --line_up: one more picture for the first so many metres, where both ears hear the same click. Walls and places look up their evidence in it (0 = off; Agree in echo_model.py, meet in sound.py)")
p.add_argument("--log", action="store_true", help="log loudness, standardised (with --line_up, --views or --delay)")
p.add_argument("--gain", type=float, default=0, help="loudness times distance to this power, e.g. 1 (0 = off; with --line_up, --views or --delay)")
p.add_argument("--root", action="store_true", help="square root of the loudness, after --gain (with --line_up, --views or --delay)")
p.add_argument("--beam", action="store_true", help="add a layer that puts every echo back to the places it can have come from (Beam in echo_model.py), with --bins")
p.add_argument("--view", default="87,58", help="field of view of the depth camera in degrees, for --beam: 87,58 = Paris (RealSense D455), 85,54 = Berkeley (ZED at 1280 x 720)")
p.add_argument("--beam_size", type=float, default=1.0, help="with --beam: how many numbers the layer works with, e.g. 1.5 = half as many again")
p.add_argument("--whole", type=int, default=0, help="with --beam: how many numbers describe the sound of the whole recording, e.g. 32 (0 = off)")
p.add_argument("--average_room", action="store_true", help="with --beam: the layer starts from the odds of the average training room, the sound corrects them")
p.add_argument("--drop", type=float, default=0.0, help="with --beam: share of the numbers per place that training leaves out at random, e.g. 0.1 (0 = off)")
p.add_argument("--before_after", action="store_true", help="with --beam: every moment of the sound also hears what comes before and after it")
p.add_argument("--gaps", default="1,3,9,27", help="with --before_after: how far apart the moments are that each step listens to, in columns. 1,3,9,27 together reach 80 of the 256 columns to both sides")
p.add_argument("--all_moments", action="store_true", help="with --beam: every moment of the sound can listen to all others and picks the ones that matter")
p.add_argument("--along_ray", action="store_true", help="with --beam: the distances of one tile compare notes, e.g. a wall that echoes hides what is behind it")
p.add_argument("--corners", action="store_true", help="with --walls: a wall meets the floor and the ceiling, and that corner sends the sound straight back, too. How high the room is comes from the training maps")
p.add_argument("--smooth", type=int, default=0, help="with --beam: directions that are next to each other sound alike. Learn so many x so many directions, e.g. 5, and blend the ones in between (0 = all 16 x 16 on their own)")
p.add_argument("--decay", type=float, default=0.0, help="with --beam: pull the weights of the layer towards zero so strongly, e.g. 0.3 (0 = 0.01, as usual)")
p.add_argument("--against_average", action="store_true", help="every pitch and moment against its average over the training recordings: what is always there (loudspeaker, robot) goes away (with --line_up, --views or --delay)")
p.add_argument("--one_ear", type=float, default=0.0, help="training: switch one ear off in this share of the recordings, e.g. 0.2 (0 = off; with --line_up, --views or --delay)")
p.add_argument("--bands", type=int, default=16, help="with --beam: how many bands of pitches the layer keeps apart, e.g. 32")
p.add_argument("--picture", action="store_true", help="with --beam: every distance also hears what the whole picture says about it")
p.add_argument("--deeper", type=int, default=0, help="with --beam: so many more looks at the neighbouring tiles and distances, e.g. 2")
p.add_argument("--find_ears", action="store_true", help="with --beam: learn how far below and ahead of the camera the ears are")
p.add_argument("--edges", action="store_true", help="with --beam: learn how to enlarge the 16 x 16 tiles to 64 x 64, so that edges can be sharp")
p.add_argument("--colour", type=float, default=0.0, help="training: random smooth change of loudness over the pitches, in dB, e.g. 3 (0 = off; with --line_up, --views or --delay)")
p.add_argument("--faster", action="store_true", help="with --beam: keep all steps of the layer in the memory of the graphics card. Same numbers, less time, more memory")
p.add_argument("--walls", type=int, default=0, help="with --beam: numbers per direction that a flat wall can face, e.g. 8 (0 = off)")
p.add_argument("--tilt", default="0", help="with --beam: the depth camera looks up by so many degrees (below 0 = down). auto = work it out from the floor in the training maps")
p.add_argument("--outline", type=int, default=0, help="with --beam: first find the walls all around, also behind the robot, then draw the picture (Outline in echo_model.py). Numbers per direction, e.g. 4 (0 = off)")
p.add_argument("--outline_w", type=float, default=0.3, help="with --outline: the picture that the walls alone give is also part of the training goal, so many times")
p.add_argument("--few_walls", type=float, default=0.0, help="with --outline: every wall that the layer believes in costs so much, so that it does not see walls where there are none, e.g. 0.003 (0 = off)")
p.add_argument("--wall_step", type=float, default=30, help="with --walls: degrees from one direction to the next")
p.add_argument("--beam_lr", type=float, default=0.001, help="learning rate of the beam layer next to a U-Net (it starts from random numbers, the U-Net from ImageNet)")
p.add_argument("--cache", action="store_true", help="keep the processed Paris data in memory (always on for --feats sonar and the options above)")
p.add_argument("--fresh", action="store_true", help="keep only the sound in memory and make the pictures of sound.py on the graphics card, batch by batch: for tens of thousands of recordings")
p.add_argument("--share", default="", help="folder for the processed data, one per data set: the first run fills it, runs at the same time or later use the same copy (with --line_up, --views or --delay)")
p.add_argument("--epoch_size", type=int, default=0, help="recordings per epoch, a new random choice every time (0 = all): large training sets are then checked on validation more often")
p.add_argument("--sim_share", type=float, default=0, help="with --epoch_size: this share of every epoch comes from the simulated rooms (places whose name starts with Sim), e.g. 0.5. 0 = all recordings are drawn equally often")
p.add_argument("--fixed_batches", action="store_true", help="reuse the same batches every epoch, as all runs before 2026-12-22 did")
p.add_argument("--ema", type=float, default=0.0, help="decay per step of an exponential moving average of the weights (0 = off), used for validation, best.pt and test")
p.add_argument("--average", type=float, default=0.0, help="also try the average of the weights over the end of the training: 2 = about its last fifth, 7 = its last tenth (0 = off)")
p.add_argument("--cosine", action="store_true", help="cosine learning rate decay to 1%% of --lr at the last epoch")
p.add_argument("--cosine_time", action="store_true", help="the same over --max_minutes instead of --epochs, step by step: every run takes the time it was given, however fast the machine is")
p.add_argument("--arch", default="authors", help="authors = authors' unet_256; beam = only the --beam layer, no U-Net; otherwise an encoder name for segmentation_models_pytorch, e.g. resnet34")
p.add_argument("--encoder_weights", default="imagenet", help="pretrained weights for --arch (imagenet, or none for random start)")
p.add_argument("--freq_mask", type=int, default=0, help="training: blank one random band of up to this many frequency rows per sample (0 = off)")
p.add_argument("--bins", type=int, default=0, help="predict odds for this many distances per pixel (even steps in log depth, 0.2 m to max depth) instead of one depth (0 = off)")
p.add_argument("--ask", action="store_true", help="picture tiles look up their answer in the sound (echo_model.py) instead of a U-Net with skip connections")
p.add_argument("--input", default="echo", choices=["echo", "photo", "depth"], help="photo or depth: train a teacher that sees the camera photo or the true depth map")
p.add_argument("--teacher", default="", help="folder of a finished --input photo or --input depth run to learn from")
p.add_argument("--match_w", type=float, default=0.2, help="weight of the loss that pulls the echo network's code towards the teacher's")
p.add_argument("--teacher_odds", type=float, default=0, help="share of the training goal that comes from the teacher's odds, e.g. 0.5")
p.add_argument("--context", type=int, default=0, help="also hear up to this many earlier echoes (same room, same split)")
p.add_argument("--context_s", type=float, default=2.1, help="how many seconds back --context may go")
p.add_argument("--context_every", type=int, default=1, help="with --context: only every second (third ...) of the earlier echoes, so that the robot has moved farther in between")
p.add_argument("--remember", default="", help="with --context and --outline: look for every wall in the earlier echoes, for these movements in metres per recording, e.g. 0,0.12,0.25,0.4,0.55")
p.add_argument("--remember_turns", default="0", help="with --remember: and for these turns to the right in degrees per recording, e.g. --remember_turns=-8,0,8")
p.add_argument("--moved", default="", help="with --context and --outline: look for every wall in the earlier echoes, where it was then. The movement is known, from this file (how_far.py --path). A robot knows it from its wheels and a gyroscope")
p.add_argument("--vote", action="store_true", help="with --remember: a map of the walls for every movement, and all walls together vote for the movement that fits")
p.add_argument("--stretch", type=float, default=0.0, help="training: half of the samples become a room up to this many times bigger or smaller (e.g. 1.3, 0 = off)")
p.add_argument("--mixup", type=float, default=0.0, help="training: blend pairs of samples, strength of the Beta distribution (e.g. 0.2, 0 = off)")
p.add_argument("--two_rooms", type=float, default=0.0, help="training: chance that a second recording is laid over this one, a new room with the walls of both (e.g. 0.5, 0 = off)")
p.add_argument("--time_mask", type=int, default=0, help="training: blank one random stretch of up to this many time columns per sample (0 = off)")
p.add_argument("--skip_holes", type=int, default=0, help="training: also leave out the pixels up to this far from a hole in the depth map, e.g. 1 (0 = off)")
p.add_argument("--label_sd", type=float, default=1.0, help="width (standard deviation) of the soft label for --bins, in bins")
p.add_argument("--outside", type=float, default=0.0, help="with --bins: the training goal also counts, so many times, the share of the odds that is more than 25%% off (0 = off)")
p.add_argument("--amp", action="store_true", help="mixed precision: 16 bit numbers where that is safe")
p.add_argument("--add_bv1", default="", help="also train on BatVision V1 (Berkeley) data from this folder, converted to the Paris format")
p.add_argument("--bv1_ratio", type=float, default=1.0, help="Berkeley samples per Paris training sample in each epoch (a new random draw every epoch)")
p.add_argument("--bv1_shift", type=int, default=634, help="drop this many samples from the start of Berkeley audio so the direct sound lines up with Paris (measured by cross_bv1_bv2.py)")
p.add_argument("--init", default="", help="start from these weights (e.g. a BatVision V1 best.pt) instead of random")
p.add_argument("--tta", action="store_true", help="test: also score the average of the normal and the mirrored prediction (both ears only)")
p.add_argument("--adapt", action="store_true", help="test: also score after measuring the batch norm layers again on the test sounds (no depth maps used)")
p.add_argument("--save_preds", action="store_true", help="save best-epoch test predictions (for seed ensembles)")
p.add_argument("--shuffle_audio", action="store_true", help="at test time, give each sample the audio of a sample from another location")
a = p.parse_args()
warnings.filterwarnings("ignore", message="All-NaN slice")

# Newer torchaudio versions need an extra package to read .wav files.
# soundfile gives the same float32 values in [-1, 1], so we use it instead.
def _sf_load(path):
    w, sr = sf.read(path, dtype="float32", always_2d=True)
    return torch.from_numpy(np.ascontiguousarray(w.T)), sr
torchaudio.load = _sf_load

sys.path.insert(0, a.authors_code)
from dataloader.BatvisionV2_Dataset import BatvisionV2Dataset  # noqa: E402
from dataloader.BatvisionV1_Dataset import BatvisionV1Dataset  # noqa: E402
from models.unetbaseline_model import define_G  # noqa: E402
from utils_criterion import compute_errors  # noqa: E402
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from odds import NEAR, decide, odds_loss, pack  # noqa: E402
import echo_model  # noqa: E402

MAX_D = a.max_depth or (12.0 if a.dataset == "bv1" else 30.0)
assert not (a.dataset == "bv1" and (a.holdout or a.shuffle_audio)), "--holdout and --shuffle_audio are for bv2 only"
new_sound = a.line_up or a.views != "30" or a.delay > 0 or a.log or a.gain > 0 or a.root or a.beam  # the input pictures of sound.py
assert not (a.against_average or a.one_ear) or new_sound, "--against_average and --one_ear need the pictures of sound.py"
assert not (a.against_average and (a.stretch or a.log)), "--against_average does not go with --stretch or --log"
assert not a.colour or (new_sound and not a.log), "--colour needs the pictures of sound.py, with loudness that is not logarithmic"
assert a.beam or not (a.walls or a.outline), "--walls and --outline need --beam"
assert not a.click or (a.delay and a.line_up), "--click needs --delay and --line_up"
assert not a.meet or (a.beam and a.line_up and not (a.context or a.stretch)), "--meet needs --beam and --line_up, and does not go with --context or --stretch"
assert not a.remember or (a.context and a.outline and a.context_s >= a.context * a.context_every), "--remember needs --context, --outline and a --context_s that is long enough"
assert not a.moved or (a.context and a.outline and a.context_s >= a.context * a.context_every and not (a.remember or a.stretch or a.mixup)), "--moved needs --context, --outline and a --context_s that is long enough, and does not go with --remember, --stretch or --mixup"
assert not a.sim_share or a.epoch_size, "--sim_share needs --epoch_size"
assert not a.vote or a.remember, "--vote needs --remember"
MOVES = "known" if a.moved else [(float(v) * a.context_every, float(np.radians(float(b))) * a.context_every) for v in a.remember.replace(",", " ").split() for b in a.remember_turns.replace(",", " ").split()]  # per echo that is heard
if new_sound:
    import sound  # noqa: E402
assert not (a.fresh or a.share) or (new_sound and not a.overfit), "--fresh and --share need --line_up, --views or --delay"
own_net = a.ask or a.input != "echo"  # the network of echo_model.py
if own_net:
    assert a.arch != "authors" and a.bins, "--ask and --input photo or depth need --arch (e.g. resnet34) and --bins"
if own_net or a.context or a.stretch:
    assert a.dataset == "bv2" and not (a.add_bv1 or a.overfit or a.shuffle_audio), "these options are for plain Paris training"
    a.cache = True
if a.input != "echo":
    assert not (a.ask or a.teacher or a.context or a.stretch or a.freq_mask or a.feats != "mag"), "a teacher sees a picture, leave out the echo options"
assert not a.two_rooms or (a.fresh and a.line_up and not a.teacher), "--two_rooms needs --fresh and --line_up, and does not go with --teacher"
assert not a.teacher or ((a.ask or a.beam) and not a.stretch), "--teacher needs --ask or --beam, and can't be combined with --stretch (photos can't be stretched)"
assert not a.teacher_odds or a.teacher, "--teacher_odds needs --teacher"
assert not a.mixup or (a.bins and not a.teacher), "--mixup needs --bins and can't be combined with --teacher"


class AudioFeats(torch.utils.data.Dataset):
    """Paris samples with other audio features. Same rows, same depth processing and same STFT settings
    (n_fft 512, window 64, hop 16, audio cut at 2 x 30 m / 340 m/s) as the authors' loader; then resized to 256 x 256.
    logmag: log(magnitude + 1e-4), standardised with fixed numbers from training samples.
    logmag_ipd: adds cos and sin of the left-right phase difference per time-frequency bin."""
    def __init__(self, base, kind, stats=None):
        from dataloader.utils_dataset import get_transform
        self.base, self.kind, self.stats = base, kind, stats
        self.instances, self.root = base.instances, base.root_dir
        self.n = int((2 * MAX_D / 340) * 44100)
        self.win = torch.hann_window(64)
        self.tf = get_transform(cfg, convert=False)
        self.dtf = get_transform(cfg, convert=True, depth_norm=True)

    def __len__(self):
        return len(self.instances)

    def __getitem__(self, i):
        r = self.instances.iloc[i]
        d = np.load(os.path.join(self.root, r["depth path"], r["depth file name"])).astype(np.float32) / 1000
        d[d > MAX_D] = MAX_D
        w, sr = torchaudio.load(os.path.join(self.root, r["audio path"], r["audio file name"]))
        w = w[:, :self.n]
        if self.kind == "sonar":
            w = torch.from_numpy(self.stats.compress(w.numpy()))
        X = torch.stft(w, n_fft=512, win_length=64, hop_length=16, window=self.win,
                       center=True, pad_mode="reflect", return_complex=True)
        mag = X.abs()
        if self.kind == "mag":
            f = mag
        else:
            f = torch.log(mag + 1e-4)
            if self.stats is not None and self.kind != "sonar":
                f = (f - self.stats[0]) / self.stats[1]
            if self.kind == "logmag_ipd":
                c = X[0] * X[1].conj()
                c = c / (X[0].abs() * X[1].abs() + 1e-8)
                f = torch.cat([f, c.real[None], c.imag[None]])
        return self.tf(f), self.dtf(d)


class Chirp:
    """Time zero and pulse compression. The emitted chirp is estimated from training recordings: the direct sound
    (speaker to ear) is lined up over many recordings and averaged, so the changing room echoes average out."""
    PRE, LEN = 32, 224      # template starts 32 samples before the direct sound and lasts about 5 ms
    SEARCH = 2000           # the direct sound is looked for in the first 2,000 samples (45 ms)

    def __init__(self, waves):
        n = self.SEARCH + self.LEN  # only the start is needed, and real recordings differ in length by a sample or so
        waves = np.concatenate([np.pad(w[:, :n], ((0, 0), (0, max(0, n - w.shape[1])))) for w in waves]).astype(np.float64)
        first = np.array([self.onset(w) for w in waves])
        cut = np.stack([self.take(w, t) for w, t in zip(waves, first)])
        self.t = cut[0] / (np.linalg.norm(cut[0]) + 1e-12)
        for _ in range(5):  # line up with the current average, average again
            pos, score = zip(*[self.find(w) for w in waves])
            cut = np.stack([self.take(w, q + self.PRE) for w, q in zip(waves, pos)])
            cut /= np.linalg.norm(cut, axis=1, keepdims=True) + 1e-12
            self.t = cut.mean(0); self.t /= np.linalg.norm(self.t)
        self.t *= np.hanning(2 * 16)[:16].tolist() + [1.0] * (self.LEN - 48) + np.hanning(2 * 32)[32:].tolist()
        self.t /= np.linalg.norm(self.t)
        pos, score = zip(*[self.find(w) for w in waves])
        self.pos, self.score = np.array(pos), np.array(score)
        self.zero = int(np.median(self.pos))

    def onset(self, w):
        e = np.abs(w[:self.SEARCH]); return int(np.argmax(e > 0.3 * e.max()))

    def take(self, w, t):
        a0 = max(t - self.PRE, 0); c = w[a0:a0 + self.LEN]
        return np.pad(c, (0, self.LEN - len(c)))

    def find(self, w):
        """Start of the best match with the template in the first part of the recording, and its correlation (0 to 1)."""
        c = np.correlate(w[:self.SEARCH + self.LEN], self.t, mode="valid")
        q = int(np.argmax(c))
        return q, c[q] / (np.linalg.norm(w[q:q + self.LEN]) + 1e-12)

    def deconvolve(self, w, reg=0.03):
        n = 2 ** int(np.ceil(np.log2(w.shape[-1] + self.LEN)))
        T = np.fft.rfft(self.t, n); P = np.abs(T) ** 2
        return np.fft.irfft(np.fft.rfft(w, n) * np.conj(T) / (P + reg * P.max()), n)[..., :w.shape[-1]]

    def compress(self, w):
        out = np.zeros_like(w)
        for k in range(len(w)):  # each ear has its own time zero, so any recording delay between the ears is removed too
            d = self.find(w[k].astype(np.float64))[0] - self.zero
            x = w[k][d:] if d >= 0 else np.concatenate([np.zeros(-d, w.dtype), w[k]])
            x = x[:w.shape[1]]
            out[k] = self.deconvolve(np.pad(x, (0, w.shape[1] - len(x))).astype(np.float64))
        return out


def make_chirp(ds, n=200):
    waves = []
    for j in np.linspace(0, len(ds) - 1, min(n, len(ds))).astype(int):
        r = ds.instances.iloc[int(j)]
        waves.append(torchaudio.load(os.path.join(ds.root_dir, r["audio path"], r["audio file name"]))[0].numpy())
    c = Chirp(waves)
    left, right = c.pos[0::2], c.pos[1::2]
    q = lambda v: "/".join(f"{x:.0f}" for x in np.percentile(v, [5, 50, 95]))
    env = lambda x: np.abs(np.fft.ifft(np.fft.fft(x) * np.r_[1, 2 * np.ones(len(x) // 2 - 1), 1, np.zeros(len(x) // 2 - 1)]))
    width = lambda x: int((env(x) > env(x).max() / 2).sum())
    pad = np.pad(c.t, (512, 1024 - c.LEN + 512))
    print(f"chirp estimate from {len(waves)} recordings: match with single recordings, median {np.median(c.score):.2f}")
    print(f"  direct sound starts at sample (5/50/95%): left {q(left)}, right {q(right)}, left minus right {q(left - right)}")
    print(f"  pulse width at half height: {width(pad)} samples before compression, {width(c.deconvolve(pad))} after")
    assert np.median(c.score) > 0.5, "the direct sound is not alike across recordings, so pulse compression would not work"
    return c


class Pictures(torch.utils.data.Dataset):
    """Paris samples for a teacher: the camera photo, or the true depth map (log distance, and where there is a reading), as the input."""
    def __init__(self, base, kind):
        self.base, self.kind, self.instances, self.root = base, kind, base.instances, base.root_dir

    def __len__(self):
        return len(self.instances)

    def __getitem__(self, i):
        import cv2
        d = self.base[i][1]
        if self.kind == "depth":
            return torch.cat([torch.log((d * MAX_D).clamp(min=NEAR) / NEAR) / np.log(MAX_D / NEAR), (d > 0).float()]), d
        r = self.instances.iloc[i]
        path = os.path.join(self.root, str(r["camera path"]), str(r["camera file name"]))
        im = cv2.imread(path)
        assert im is not None, f"photo not found: {path}"
        im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)[:, :, ::-1] / 255.0  # squashed to a square, like the depth map
        im = (im - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]                          # the numbers ImageNet networks expect
        return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))).float(), d


def array(name, shape, dtype, fill):
    """An array in memory, or with --share in a file that all runs open: made by the first run, kept in memory only once,
    and if memory gets short the computer can let go of parts of it and read them again."""
    if not a.share:
        x = torch.empty(shape, dtype=dtype)
        fill(x)
        return x
    import fcntl
    os.makedirs(a.share, exist_ok=True)
    path = os.path.join(a.share, name + ".npy")
    with open(path + ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # a second run waits here until the first one has finished the file
        if not os.path.exists(path):
            x = np.lib.format.open_memmap(path + ".part", "w+", str(dtype).split(".")[1], tuple(shape))
            fill(torch.from_numpy(x))
            x.flush()
            os.replace(path + ".part", path)
    x = torch.from_numpy(np.load(path, mmap_mode="c"))
    assert x.shape == tuple(shape), f"{path} belongs to other data, use another folder for --share"
    return x


class DepthOnly(torch.utils.data.Dataset):
    def __init__(self, ds):
        self.ds = ds

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[i][1]


class Cached(torch.utils.data.Dataset):
    """All samples of a dataset, processed once and kept in memory. norm: (mean, sd) maps for the audio, or None.
    x: the input pictures, if they are ready already. name: of the table, for --share."""
    earlier = None  # --context: for every sample the numbers of the samples before it
    moved = None    # --moved: for every sample where the robot was back then
    code = None     # --teacher: the teacher's code for every sample, normal and mirrored
    goal = None     # --teacher_odds: the teacher's odds for every sample, 32 x 32 tiles

    def __init__(self, ds, norm=None, x=None, name=""):
        self.instances = ds.instances
        if x is not None:
            def fill(out):
                for n, y in enumerate(DataLoader(DepthOnly(ds), batch_size=64, num_workers=a.workers, generator=torch.Generator())):
                    out[64 * n:64 * n + 64] = y
            self.x, self.y = x, array(f"{name}_depth_{MAX_D:g}", (len(ds), 1, 256, 256), torch.float16 if a.share else torch.float32, fill)
            return
        parts = list(DataLoader(ds, batch_size=64, num_workers=a.workers, generator=torch.Generator()))  # own generator: leaves the network's random start unchanged
        self.x, self.y = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        if norm is not None:
            self.x = (self.x - norm[0]) / norm[1]

    def __len__(self):
        return len(self.y)  # x can be longer: earlier echoes that are only heard stand at its end

    def __getitem__(self, i):
        return self.x[i].float(), self.y[i].float()


class CachedBatches:
    """Same batches as a DataLoader, cut straight out of a Cached dataset."""
    def __init__(self, ds, shuffle, g):
        self.ds, self.shuffle, self.g = ds, shuffle, g

    def __iter__(self):
        torch.empty((), dtype=torch.int64).random_(generator=self.g)  # a DataLoader draws one number first: same order
        order = torch.randperm(len(self.ds), generator=self.g) if self.shuffle else torch.arange(len(self.ds))
        if self.shuffle and a.sim_share:
            made, n = torch.from_numpy(self.ds.instances["audio path"].str.startswith("Sim").values)[order], round(a.sim_share * a.epoch_size)
            order = torch.cat([order[made][:n], order[~made][:a.epoch_size - n]])
            order = order[torch.randperm(len(order), generator=self.g)]
        elif self.shuffle:
            order = order[:a.epoch_size or None]
        for idx in order.split(a.batch_size):
            x = self.ds.x[idx].float()  # some are kept with 16 bits to save memory
            if self.ds.earlier is not None:
                x = torch.cat([x] + [self.ds.x[e[idx]] for e in self.ds.earlier], 1)
            if self.ds.moved is not None:
                x.moved = self.ds.moved[idx]  # for ready(), which puts it behind the pictures
            yield x, self.ds.y[idx].float(), *[v[idx] for v in (self.ds.code, self.ds.goal) if v is not None]


FEAT_STATS = []
RawParis = BatvisionV2Dataset
VIEWS = [float(m) for m in a.views.split(",")]
SOUND = {}  # from the training recordings: the average direct sound, and mean and sd of every kind of picture


START = 330  # sample where the direct sound typically starts ...
if new_sound:
    START = sound.START if a.line_up else START  # ... or where --line_up puts it
    NEED = max(int(2 * m / 340 * 44100) for m in VIEWS + [a.delay, a.meet]) + START  # samples that the pictures are made of


def sounds(ds):
    """All recordings of a dataset, lined up if --line_up says so. In portions: tens of thousands of recordings have to fit."""
    wave = sound.load(ds.root_dir, ds.instances, min(sound.KEEP, NEED + sound.SEARCH + sound.LONG))
    if not a.line_up:
        return wave
    quiet = torch.cat([sound.no_rumble(w)[..., :sound.SEARCH + sound.LONG] for w in wave.split(1024)])
    if "form" not in SOUND:  # the first dataset is the training set; a few thousand recordings are plenty for an average
        SOUND["form"] = array("direct_sound", (sound.LONG,), torch.float32, lambda x: x.copy_(sound.direct_sound(quiet[::max(1, len(quiet) // 4096)])))
    begin = torch.cat([sound.starts(q, SOUND["form"]) for q in quiet.split(1024)])
    print("lined up: the direct sound started at sample (5/50/95%) " + "/".join(f"{v:.0f}" for v in np.percentile(begin, [5, 50, 95]))
          + ", left minus right " + "/".join(f"{v:.0f}" for v in np.percentile(begin[:, 0] - begin[:, 1], [5, 50, 95])))
    for w, b in zip(wave.split(1024), begin.float().mean(1).round().long().split(1024)):
        w.copy_(sound.line_up(w, b))
    learn_forms(wave)
    return wave


def learn_forms(wave):
    """The average direct sound of each ear in recordings that are lined up. The first dataset is the training set."""
    if (a.click or a.meet or a.two_rooms) and "forms" not in SOUND:
        SOUND["forms"] = array("direct_sounds", (2, sound.LONG), torch.float32, lambda x: x.copy_(sound.direct_sounds(wave[::max(1, len(wave) // 4096)])))
        if a.two_rooms:
            print(f"two rooms laid over each other: {100 * sound.left_over(wave[::max(1, len(wave) // 4096)], SOUND['forms']):.0f}% of the second direct sound stays after the average one is taken away")


def raw_pictures(w):
    """The pictures of sound.py for a few recordings: two ears per view, then the delay between the ears."""
    from dataloader.utils_dataset import get_transform
    small = get_transform(cfg, convert=False)
    first = [0 if m >= MAX_D else START for m in VIEWS]
    v = [sound.spectrogram(w, m, s) for m, s in zip(VIEWS, first)]
    v = [sound.gain(q, m, s, START, a.gain) for q, m, s in zip(v, VIEWS, first)] if a.gain else v
    v = [q.sqrt() for q in v] if a.root else v
    v = [torch.log(q + 1e-4) for q in v] if a.log else v
    if a.delay:
        v.append(sound.delays(sound.clicks(w, SOUND["forms"]), a.delay, START, a.click) if a.click else sound.delays(w, a.delay, START))
    v = [small(q) for q in v]
    if a.meet:  # twice as long as the others, so it comes in two parts
        v.append(sound.meet(sound.clicks(w, SOUND["forms"]), a.meet, START)[:, 0].unflatten(-1, (2, 256)).transpose(1, 2))
    return torch.cat(v, 1)


KINDS = [slice(2 * k, 2 * k + 2) for k in range(len(VIEWS))] + ([slice(2 * len(VIEWS), 2 * len(VIEWS) + 1)] if a.delay else [])
HEARD = 2 * len(VIEWS) + (a.delay > 0)  # so many channels per echo, and after them the two parts of the picture of --meet
KINDS += [slice(HEARD, HEARD + 2)] if a.meet else []
ECHOES = 1 + a.context             # recordings that are heard together
LOUD = 2 * len(VIEWS) * ECHOES     # so many channels show loudness, the ones after them the delay between the ears


def by_kind(x):
    """(recordings, echoes, channels, ...) to (recordings, channels, ...): first the far view of all echoes, then the near view of all echoes, then the delays."""
    return x[:, 0] if ECHOES == 1 else torch.cat([x[:, :, k].flatten(1, 2) for k in KINDS], 1)


def learn_scale(x):
    """Mean and sd of every kind of picture, and where in the pictures the direct sound and every metre of distance are."""
    SOUND["norm"] = [(float(q.mean()), float(q.std())) for q in (x[:, k].float() for k in KINDS)]
    if a.against_average:  # mean and sd of every single place in the pictures, over the recordings and their mirror images
        SOUND["place"] = []
        for n, k in enumerate(KINDS):
            q = x[:, k].float()
            both = [(v + v.flip(-2 if n >= len(VIEWS) else 0)) / 2 for v in (q.mean(0), q.square().mean(0))]
            SOUND["place"].append((both[0], (both[1] - both[0] ** 2 + 0.01 * SOUND["norm"][n][1] ** 2).sqrt()))
    ranges = [m for m in VIEWS for _ in "LR"] + [a.delay] * (a.delay > 0)  # of every channel, in metres
    per_sample = [256 / (int(2 * m / 340 * 44100) + (0 if m >= MAX_D else START)) for m in ranges] + [256 / (int(2 * a.meet / 340 * 44100) + START)] * (a.meet > 0)
    SOUND["t0"] = [START * w - 0.5 for w in per_sample]  # column where the direct sound starts
    SOUND["per_m"] = [2 / 340 * 44100 * w for w in per_sample]  # columns per metre of distance


def to_scale(part, n):
    """One kind of picture (number n) on the scale the network expects."""
    mean, sd = SOUND["norm"][n]
    if a.against_average:
        mean, sd = (v.to(part.device) for v in SOUND["place"][n])
        return (part.float() - mean) * (SOUND["norm"][0][1] / sd)
    if a.log:
        return (part.float() - mean) / sd
    if n > 0:  # bring the added pictures to the scale of the first one, which stays as the authors have it
        return (part.float() - (mean if a.delay and n == len(VIEWS) else 0)) * (SOUND["norm"][0][1] / sd)
    return part


def sound_pictures(ds, name):
    """The input pictures for all recordings of a dataset, or with --fresh the recordings themselves."""
    if a.fresh:
        wave = array(f"{name}_sound_{NEED}{'_lined_up' * a.line_up}", (len(ds), 2, NEED), torch.float32, lambda x: x.copy_(sounds(ds)[..., :NEED]))
        learn_forms(wave)  # with --share another run may have lined the recordings up already
        if "norm" not in SOUND:
            some = wave[torch.linspace(0, len(wave) - 1, min(len(wave), 2048)).long()]
            learn_scale(torch.cat([raw_pictures(w.to(device)).half().cpu() for w in some.split(64)]))
        return wave
    wave = sounds(ds)
    x = torch.empty(len(wave), HEARD + 2 * (a.meet > 0), 256, 256, dtype=torch.float16)  # 16 bits: simulated rooms take a lot of memory
    for n in range(0, len(wave), 64):
        x[n:n + 64] = raw_pictures(wave[n:n + 64])
    if "norm" not in SOUND:
        learn_scale(x[:2048])
    for n, k in enumerate(KINDS):
        if a.log or a.against_average or n > 0:
            for part in x.split(256):
                part[:, k] = to_scale(part[:, k], n).half()
    return x


def ready(audio):
    """A batch as the network wants to see it."""
    moved = getattr(audio, "moved", None)
    if not a.fresh:
        x = by_kind(audio.to(device).unflatten(1, (ECHOES, -1))) if new_sound and a.context else audio[:, pick].to(device)
    else:
        x = raw_pictures(audio.to(device).unflatten(1, (ECHOES, 2)).flatten(0, 1))
        x = by_kind(torch.cat([to_scale(x[:, k], n) for n, k in enumerate(KINDS)], 1).unflatten(0, (-1, ECHOES)))
    return x if moved is None else echo_model.with_movement(x, moved)


def BatvisionV2Dataset(cfg, f, location_blacklist=None, _V2=BatvisionV2Dataset):  # same call for both datasets
    if a.dataset == "bv1":
        return BatvisionV1Dataset(cfg, f)
    ds = _V2(cfg, f, location_blacklist=location_blacklist)
    if a.input != "echo":
        return Cached(Pictures(ds, a.input))
    if new_sound:
        name = f[:-4] + (f"_without_{'_'.join(sorted(location_blacklist))}" if location_blacklist else "")
        return Cached(ds, x=sound_pictures(ds, name), name=name)
    if a.feats == "mag":
        return Cached(ds) if a.cache else ds
    if a.feats == "sonar":
        if not FEAT_STATS:  # chirp and per-bin mean and sd: training rows only (without the held-out room, if any)
            tr = _V2(cfg, "train.csv", location_blacklist=[a.holdout] if a.holdout else None)
            chirp = make_chirp(tr)
            x = Cached(AudioFeats(tr, "sonar", chirp)).x
            mu = x.mean(dim=(0, 1))  # over recordings and both ears, so mirroring stays exact
            sd = (x - mu).pow(2).mean(dim=(0, 1)).sqrt()
            FEAT_STATS.extend([chirp, (mu, sd.clamp(min=0.1 * float(sd.median())))])
        return Cached(AudioFeats(ds, "sonar", FEAT_STATS[0]), FEAT_STATS[1])
    if not FEAT_STATS:  # fixed standardisation numbers from 64 training samples spread over all rooms
        raw = AudioFeats(_V2(cfg, "train.csv"), "logmag")
        x = torch.stack([raw[int(j)][0] for j in np.linspace(0, len(raw) - 1, 64)])
        FEAT_STATS.extend([float(x.mean()), float(x.std())])
        print(f"log magnitude standardisation: mean {FEAT_STATS[0]:.3f}, sd {FEAT_STATS[1]:.3f}")
    ds = AudioFeats(ds, a.feats, FEAT_STATS)
    return Cached(ds) if a.cache else ds
device = "cuda" if torch.cuda.is_available() else "cpu"
n_gpu = torch.cuda.device_count()
cfg = NS(dataset=NS(dataset_dir=a.data, audio_format="spectrogram", preprocess="resize",
                    depth_norm=True, images_size=256, max_depth=MAX_D))

random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
os.makedirs(a.out, exist_ok=True)
print(f"device: {device}, GPUs: {n_gpu}, dataset: {a.dataset}, max depth {MAX_D} m, channels: {a.channels}, seed: {a.seed}")

ALL_LOCS = sorted(d for d in os.listdir(a.data) if os.path.isdir(os.path.join(a.data, d))) if a.dataset == "bv2" else []
if a.holdout:
    assert a.holdout in ALL_LOCS, f"--holdout must be one of {ALL_LOCS}"
seen = [a.holdout] if a.holdout else None                       # rooms to hide from training
unseen = [L for L in ALL_LOCS if L != a.holdout] if a.holdout else None  # rooms to hide from testing
train_set = BatvisionV2Dataset(cfg, "train.csv", location_blacklist=seen)
val_set = BatvisionV2Dataset(cfg, "val.csv", location_blacklist=seen)
test_set = BatvisionV2Dataset(cfg, "test.csv", location_blacklist=unseen)
test_sets = {"": test_set}
if a.holdout:  # the unseen room: its test rows (to compare with the normal model) and all its rows
    test_sets = {f", unseen room {a.holdout}, test rows": test_set,
                 f", unseen room {a.holdout}, all rows": torch.utils.data.ConcatDataset(
                     [BatvisionV2Dataset(cfg, f, location_blacklist=unseen) for f in ("train.csv", "val.csv", "test.csv")])}
# --overfit: N samples spread evenly over the whole training set (all rooms), not N neighbours
overfit_idx = (np.linspace(0, len(train_set) - 1, a.overfit).astype(int).tolist() if a.overfit else None)
if a.overfit:
    idx = overfit_idx
    train_set = Subset(train_set, idx)
    val_set = test_set = Subset(BatvisionV2Dataset(cfg, "train.csv"), idx)
print(f"samples: train {len(train_set)}, val {len(val_set)}, " + ", ".join(f"test{k} {len(v)}" for k, v in test_sets.items()))

pick = {"both": [0, 1], "left": [0], "right": [1]}[a.channels]
assert a.feats == "mag" or a.dataset == "bv2", "--feats is for Paris (bv2)"
if a.feats == "logmag_ipd":
    assert a.channels == "both", "phase difference needs both ears"
    pick = [0, 1, 2, 3]
if a.input == "photo":
    pick = [0, 1, 2]
if new_sound and a.input == "echo":
    assert a.channels == "both" and a.feats == "mag" and a.dataset == "bv2" and not a.add_bv1, \
        "--line_up, --views, --delay and --log are for both ears, Paris, and not for --feats or --add_bv1"
    assert not (a.context and (a.stretch or a.against_average)), "--context with --line_up, --views or --delay does not go with --stretch or --against_average"
    pick = list(range(LOUD + (a.delay > 0) * ECHOES + 2 * (a.meet > 0)))
if a.context:
    assert a.channels == "both" and a.feats != "logmag_ipd" and not a.holdout, "--context is for both ears, magnitude inputs and the normal split"
    pick = pick if new_sound else list(range(2 * (a.context + 1)))  # left and right now, left and right one echo ago, ...
    for part, ds in (("train", train_set), ("val", val_set), ("test", test_set)):
        r = ds.instances.reset_index(drop=True)
        extra = [pd.read_csv(f) for f in (os.path.join(a.data, d, "before.csv") for d in ALL_LOCS) if os.path.exists(f)]  # from berkeley_rooms.py --before: only to be heard
        extra = pd.concat(extra, ignore_index=True).query("part == @part") if extra and new_sound else r[:0]
        every = pd.concat([r, extra], ignore_index=True)
        ds.earlier = echo_model.earlier(every["audio path"].str.split("/").str[0].values, pd.to_numeric(every["time"]).values, a.context, a.context_s, a.context_every,
                                         steps=all(d == "Berkeley" or d.startswith("Sim") for d in ALL_LOCS))[:, :len(ds)]
        if a.moved:
            assert all(d == "Berkeley" or d.startswith("Sim") for d in ALL_LOCS), "--moved needs recordings whose time counts the steps (berkeley_rooms.py)"
            path = pd.read_csv(a.moved)
            moved, known = echo_model.movement(path[path["part"] == part], r["audio path"].str.split("/").str[0].values, pd.to_numeric(r["time"]).values, a.context, a.context_every)
            ds.moved, ds.earlier = torch.from_numpy(moved), np.where(known.T, ds.earlier, np.arange(len(ds)))
        used = np.unique(ds.earlier[ds.earlier >= len(ds)])  # only those of them that are heard
        if len(used):
            class OnlyHeard:
                root_dir, instances = a.data, every.iloc[used].reset_index(drop=True)
                __len__ = lambda self: len(self.instances)
            ds.x = torch.cat([ds.x, sound_pictures(OnlyHeard(), f"{part}_before_{a.context}x{a.context_every}")])
            ds.earlier = np.where(ds.earlier >= len(ds), len(ds) + np.searchsorted(used, ds.earlier), ds.earlier)
        ds.earlier = torch.from_numpy(ds.earlier)
        n = (ds.earlier != torch.arange(len(ds))).sum(0)
        print(f"{part}: recordings with " + ", ".join(f"{k} earlier echoes: {int((n == k).sum())}" for k in range(a.context + 1)))


def now_only(x):
    """Take the earlier echoes away: the present one in their place."""
    if new_sound:
        kinds = x[:, :len(pick)].split([2 * ECHOES] * len(VIEWS) + [ECHOES] * (a.delay > 0), 1)
        return torch.cat([k[:, :k.shape[1] // ECHOES].repeat(1, ECHOES, 1, 1) for k in kinds] + [x[:, len(pick):]], 1)
    return x[:, :2].repeat(1, a.context + 1, 1, 1)


def mirror(x):
    """Mirrored room: swap the ears. The phase difference (left x conj right) turns into its conjugate: sin flips sign."""
    if a.input != "echo":  # a photo or depth map is simply flipped
        return torch.flip(x, dims=[-1])
    if a.context and not new_sound:
        return x.unflatten(1, (-1, 2)).flip(2).flatten(1, 2)
    if new_sound:  # swap the ears in every view; a delay picture is turned upside down
        n = LOUD
        if a.moved:  # and the robot went left instead of right
            x, moved = echo_model.without_movement(x, a.context)
        y = torch.cat([x[:, :n].unflatten(1, (-1, 2)).flip(2).flatten(1, 2), x[:, n:].flip(-2)], 1)
        return echo_model.with_movement(y, moved * moved.new_tensor([-1, 1, -1])) if a.moved else y
    if x.shape[1] == 4:
        return torch.cat([x[:, [1, 0, 2]], -x[:, 3:4]], dim=1)
    return x[:, [1, 0]]
in_ch, out_ch = len(pick) - 2 * (a.meet > 0), a.bins or 1
SEEN = in_ch  # channels that the U-Net sees and that --freq_mask and --time_mask blank: all but the ones of --meet
assert not (a.bins and (a.loss != "l1" or a.grad_w)), "--bins has its own loss, leave out --loss and --grad_w"
if a.arch == "authors":
    net = define_G(cfg, input_nc=in_ch, output_nc=out_ch, ngf=64, netG="unet_256", norm="batch",
                   use_dropout=False, init_type="normal", init_gain=0.02,
                   gpu_ids=list(range(n_gpu)))
    if a.bins:  # the odds need the raw numbers, so take off the final sigmoid
        last = (net.module if isinstance(net, nn.DataParallel) else net).model.model
        assert isinstance(last[-1], nn.Sigmoid)
        last[-1] = nn.Identity()
elif own_net:
    w = None if a.encoder_weights == "none" else a.encoder_weights
    net = echo_model.Net(a.arch, w, in_ch, a.bins, picture=a.input != "echo")
    print(f"network of echo_model.py, input {a.input}, {a.arch} encoder, weights {w}, {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters")
elif a.arch == "beam":
    assert a.beam, "--arch beam needs --beam"
    net = None
else:  # pretrained encoder: small data is the limit, so start from features learnt on ImageNet
    import segmentation_models_pytorch as smp
    w = None if a.encoder_weights == "none" else a.encoder_weights
    net = smp.Unet(a.arch, encoder_weights=w, in_channels=in_ch, classes=out_ch, activation=None if a.bins else "sigmoid")
    print(f"U-Net with {a.arch} encoder, weights {w}, {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parameters")
    if n_gpu > 1:
        net = nn.DataParallel(net)
if a.beam:
    assert a.bins and a.input == "echo" and not own_net and n_gpu <= 1, "--beam needs --bins, a U-Net and one GPU"
    first = list(range(0, 2 * len(VIEWS), 2)) + ([2 * len(VIEWS)] if a.delay else [])  # first channel of every kind of picture
    meet = dict(t0=SOUND["t0"][HEARD], per_m=SOUND["per_m"][HEARD], scale=0.23 / SOUND["norm"][0][1]) if a.meet else None
    room = None
    if a.average_room:  # every fourth pixel of up to 2,000 training maps
        room = echo_model.average_room(torch.stack([torch.as_tensor(train_set[i][1][0][2::4, 2::4]) for i in np.unique(np.linspace(0, len(train_set) - 1, 2000).astype(int))]) * MAX_D, a.bins, MAX_D)
    corners = ()
    if a.corners:
        corners = echo_model.heights(torch.stack([torch.as_tensor(train_set[i][1][0][2::4, 2::4]) for i in np.unique(np.linspace(0, len(train_set) - 1, 2000).astype(int))]) * MAX_D, [float(v) for v in a.view.split(",")])
        print(f"floor {corners[0]:.2f} m below and ceiling {corners[1]:.2f} m above the camera in most training maps")
    if a.tilt == "auto":
        found = echo_model.camera(torch.stack([torch.as_tensor(train_set[i][1][0][2::4, 2::4]) for i in np.unique(np.linspace(0, len(train_set) - 1, 2000).astype(int))]) * MAX_D, [float(v) for v in a.view.split(",")])
        print("the camera: " + (f"tilted by {found[0]:+.1f} degrees (+ = up), {found[1]:.2f} m above the floor" if found else "no floor stands out in the training maps, so taken as not tilted"))
        a.tilt = found[0] if found else 0
    memory = bool(a.remember or a.moved)
    n_echo = 1 if memory else ECHOES                     # the same ears for every echo, or all echoes at once
    beam = echo_model.Beam([2 * n_echo] * len(VIEWS) + [n_echo] * (a.delay > 0), [SOUND["t0"][k] for k in first], [SOUND["per_m"][k] for k in first], a.bins, MAX_D,
                            view=[float(v) for v in a.view.split(",")], walls=a.walls, turn=a.wall_step, size=a.beam_size, again=(not a.faster) or (memory and "before"), whole=a.whole, drop=a.drop, room=room,
                            bands=a.bands, before_after=[int(g) for g in a.gaps.split(",")] if a.before_after else (), picture=a.picture, deeper=a.deeper, find_ears=a.find_ears,
                            all_moments=a.all_moments, along_ray=a.along_ray, smooth=a.smooth, corners=corners, outline=a.outline, meet=meet, before=a.context if memory else 0, moves=MOVES, vote=a.vote, tilt=float(a.tilt))
    net = echo_model.WithBeam(net, beam, echo_model.Edges(a.bins) if a.edges else None)
    print(f"beam layer, {sum(p.numel() for p in beam.parameters()) / 1e6:.2f} M parameters")
net = net.to(device)
core = net.module if isinstance(net, nn.DataParallel) else net
if a.init:
    ik = torch.load(a.init, map_location=device)
    left = core.load_state_dict(ik["model"], strict=not a.beam)
    new = sorted({".".join(k.split(".")[:2 if k.startswith("beam.") else 1]) for k in left.missing_keys
                  if not (k.startswith("beam.listen.") and any(v in k for v in (".steps.", ".out.", ".norm.", ".ask.", ".think.")))})  # parts that the other model does not have (BeforeAfter and AllOthers change nothing at first)
    assert not left.unexpected_keys and set(new) <= {"unet", "edges", "beam.whole", "beam.tell", "beam.shift", "beam.room", "beam.picture", "beam.ears", "beam.ray"}, "--init is from another network"
    print(f"initialised from {a.init} (its epoch {ik.get('epoch')}){', not in it and new: ' + ', '.join(new) if new else ''}")
assert not ((a.mirror_aug or a.tta) and a.channels != "both"), "--mirror_aug and --tta need both ears"
pupil = None
if a.teacher and not a.test_only:
    st = json.load(open(os.path.join(a.teacher, "settings.json")))
    assert st["input"] != "echo" and st["bins"] == a.bins, "--teacher must be a finished --input photo or --input depth run with the same --bins"
    teacher = echo_model.Net(st["arch"], None, {"photo": 3, "depth": 2}[st["input"]], a.bins, picture=True).to(device)
    tk = torch.load(os.path.join(a.teacher, "best.pt"), map_location=device)
    teacher.load_state_dict(tk["model"]); teacher.eval()
    if a.beam:
        pupil = echo_model.Pupil(net.beam.mix2.out_channels).to(device)
        net.beam.remember = True
    else:
        core.decoder.load_state_dict(teacher.decoder.state_dict())
    photos = Pictures(RawParis(cfg, "train.csv", location_blacklist=seen), st["input"])
    code = torch.empty(len(photos), 2, echo_model.WIDTH, echo_model.GRID, echo_model.GRID, dtype=torch.float16)
    goals = np.empty((len(photos), a.bins, 32, 32), np.uint8) if a.teacher_odds else None
    with torch.no_grad():
        for n, (x, _) in enumerate(DataLoader(photos, batch_size=32, num_workers=a.workers)):
            n = slice(32 * n, 32 * n + len(x))
            there, back = (teacher(v.to(device), with_code=True) for v in (x, torch.flip(x, dims=[-1])))
            code[n] = torch.stack([there[1], back[1]], 1).half().cpu()
            if a.teacher_odds:  # the mean of its odds for the photo and for the mirrored photo
                goals[n] = pack(0.5 * (there[0].float().softmax(1) + torch.flip(back[0].float().softmax(1), dims=[-1])), 8)
    train_set.code, train_set.goal = code, None if goals is None else torch.from_numpy(goals)
    print(f"teacher: sees the {st['input']}, its epoch {tk['epoch']}, val d1 {tk['val']['d1']:.3f}. Its {'code' if a.beam else 'decoder and its code'} for {len(code)} training samples are used"
          + (f", and its odds are {100 * a.teacher_odds:.0f}% of the training goal" if a.teacher_odds else ""))
    del teacher, code, goals
if a.stretch:  # the column where the direct sound starts, so that only what comes after it is stretched
    if new_sound:
        T0, SCALE = torch.tensor(SOUND["t0"], device=device), None
    elif a.feats == "sonar":
        T0 = (FEAT_STATS[0].zero / 16 + 0.5) / (1 + int((2 * MAX_D / 340) * 44100) // 16) * 256 - 0.5
        SCALE = tuple(v.to(device) for v in FEAT_STATS[1])
    else:
        SCALE = None
        loud = train_set.x if a.feats == "mag" else torch.exp(train_set.x * FEAT_STATS[1] + FEAT_STATS[0])
        loud = loud.mean(dim=(0, 1, 2))
        T0 = float((loud > 0.3 * loud.max()).float().argmax())
    print(f"stretch: direct sound at column {', '.join(f'{t:.1f}' for t in np.atleast_1d(SOUND['t0'] if new_sound else T0))} of 256, half of the rooms up to {a.stretch} times bigger or smaller")
if a.amp:
    torch.backends.cudnn.benchmark = True
    if a.arch != "beam":
        (net.unet if a.beam else net).to(memory_format=torch.channels_last)  # faster for 2D layers; the beam layer is 3D
scaler = torch.amp.GradScaler(device, enabled=a.amp)


def short_numbers():
    """--amp: inside this block the network computes with 16 bit numbers where that is safe."""
    return torch.autocast(device, torch.float16 if device == "cuda" else torch.bfloat16) if a.amp else contextlib.nullcontext()


layer = [(k, v) for k, v in net.named_parameters() if not k.startswith("unet.")]
pulled = [k for k, v in layer if v.ndim > 1 and not k.endswith("room")]  # the weights, not the offsets and not the average room
opt = torch.optim.AdamW((([dict(params=net.unet.parameters())] if a.arch != "beam" else [])
                         + [dict(params=[v for k, v in layer if (k in pulled) == q], weight_decay=a.decay * q, **(dict(lr=a.beam_lr) if a.arch != "beam" else {})) for q in (True, False)])
                        if a.beam and a.decay else
                        [dict(params=net.unet.parameters()), dict(params=[v for k, v in layer], lr=a.beam_lr)]
                        if a.beam and a.arch != "beam" else net.parameters(), lr=a.lr)
if pupil is not None:
    opt.add_param_group(dict(params=list(pupil.parameters()), lr=a.lr if a.arch == "beam" else a.beam_lr))
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr * 0.01) if a.cosine else None
assert not a.cosine_time or (a.max_minutes and not a.cosine), "--cosine_time needs --max_minutes, and not --cosine"
top_lr = [g["lr"] for g in opt.param_groups]
ema_net = None
assert not (a.ema and a.average), "--ema or --average, not both"
if a.ema or a.average:
    import copy
    ema_net = copy.deepcopy(net)
ema_core = (ema_net.module if isinstance(ema_net, nn.DataParallel) else ema_net) if ema_net is not None else None
ema_steps = 0


def ema_update():
    """The averaged weights follow the new ones. The power of --average (Karras et al., CVPR 2024) needs no guess how long the training will be."""
    global ema_steps
    ema_steps += 1
    old = a.ema or (1 - 1 / ema_steps) ** (a.average + 1)
    with torch.no_grad():
        for pe, p in zip(ema_core.state_dict().values(), core.state_dict().values()):
            if pe.dtype.is_floating_point:
                pe.mul_(old).add_(p.detach(), alpha=1 - old)
            else:
                pe.copy_(p)
l1 = nn.L1Loss()


def grad_loss(pred, gt, mask, scales=(1, 2, 4, 8)):
    """Edge loss: mean |change of (pred - gt) between neighbouring valid pixels|, averaged over 4 scales.
    Zero when the predicted map has the same jumps as the true map, whatever its overall level."""
    total = 0.0
    for s in scales:
        r, m = (pred - gt)[..., ::s, ::s], mask[..., ::s, ::s]
        mx, my = m[..., :, 1:] & m[..., :, :-1], m[..., 1:, :] & m[..., :-1, :]
        dx, dy = (r[..., :, 1:] - r[..., :, :-1]).abs(), (r[..., 1:, :] - r[..., :-1, :]).abs()
        total = total + (dx[mx].sum() + dy[my].sum()) / (mx.sum() + my.sum()).clamp(min=1)
    return total / len(scales)


def loader(ds, shuffle, epoch=0):
    g = torch.Generator(); g.manual_seed(a.seed if a.fixed_batches else a.seed * 100003 + epoch)
    if isinstance(ds, Cached):
        return CachedBatches(ds, shuffle, g)
    return DataLoader(ds, batch_size=a.batch_size, shuffle=shuffle, num_workers=a.workers,
                      generator=g, pin_memory=(device == "cuda"))


def predict_odds(model, x, tta, how, odds):
    """Depth map (as a fraction of the maximum depth) from a network that predicts odds. Small batches: the odds are large."""
    out = []
    def share(z):
        with short_numbers():
            y = model(z)
        return y.float().softmax(1)
    for part in x.split(16):
        q = share(part)
        if tta:
            q = 0.5 * (q + torch.flip(share(mirror(part)), dims=[-1]))
        if odds is not None:
            odds.append(pack(q))
        out.append(decide(q, MAX_D, how) / MAX_D)
    return torch.cat(out)


def evaluate(ds, tta=False, keep=None, model=None, how="likeliest", odds=None, alone=False):
    """Authors' metrics: per image on depth in metres, pixels with true depth 0 skipped, then averaged.
    tta: average the normal prediction with the prediction for mirrored audio, flipped back.
    how, odds: only for --bins, which distance to pick from the odds, and a list that collects the odds for saving.
    alone: only for --context, take the earlier echoes away."""
    model = model if model is not None else net
    model.eval()
    errs = []
    with torch.no_grad():
        for audio, gt, *_ in loader(ds, shuffle=False):
            x = ready(audio)
            if alone:
                x = now_only(x)
            if a.bins:
                pred = predict_odds(model, x, tta, how, odds)
            else:
                pred = model(x)
                if tta:
                    pred = 0.5 * (pred + torch.flip(model(mirror(x)), dims=[-1]))
            pred = pred.cpu().numpy()
            if keep is not None:
                keep.append(pred.astype(np.float16))
            gt = gt.numpy()
            for i in range(gt.shape[0]):
                errs.append(compute_errors(gt[i] * MAX_D, pred[i] * MAX_D))
    m = np.array(errs).mean(0)
    return dict(rel=m[0], rmse=m[1], d1=m[2], d2=m[3], d3=m[4], log10=m[5], mae=m[6])


def locations(ds):
    """Location name of every sample, e.g. 'Attic'."""
    if isinstance(ds, Subset):
        return locations(ds.dataset)[ds.indices]
    return ds.instances["audio path"].str.split("/").str[0].values


class SwapAudio(torch.utils.data.Dataset):
    """Sample i keeps its own depth map but gets the audio of sample perm[i]."""
    def __init__(self, ds, perm):
        self.ds, self.perm = ds, perm

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[self.perm[i]][0], self.ds[i][1]


def wrong_audio_perm(ds, seed):
    """For each sample, a random sample recorded in a DIFFERENT location (any other sample if only one)."""
    rng = np.random.default_rng(seed)
    loc = locations(ds)
    perm = []
    for i in range(len(loc)):
        choices = np.flatnonzero(loc != loc[i])
        if len(choices) == 0:
            choices = np.array([j for j in range(len(loc)) if j != i])
        perm.append(int(rng.choice(choices)))
    return perm


class BV1asParis(torch.utils.data.Dataset):
    """Berkeley samples made to look like Paris samples (assumes both were recorded at 44.1 kHz).
    Audio: drop the first bv1_shift samples (direct sound then arrives when it does in Paris), keep the Paris clip
    length (2 x 30 m / 340 m/s), pad with silence where Berkeley clips end; same spectrogram as the Paris loader.
    Depth: metres / 30 (Paris scale); pixels at Berkeley's 12 m cap are set to 0, so the masked loss ignores them."""
    def __init__(self, root, csv):
        import pandas as _pd
        from dataloader.utils_dataset import get_transform
        self.root, self.rows = root, _pd.read_csv(os.path.join(root, csv))
        self.n = int((2 * 30.0 / 340) * 44100)
        self.spec = torchaudio.transforms.Spectrogram(n_fft=512, win_length=64, hop_length=16, power=1.0)
        self.tf = get_transform(cfg, convert=False)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        w = np.stack([np.load(os.path.join(self.root, r[c])).astype(np.float32)
                      for c in ("audio path left", "audio path right")])[:, a.bv1_shift:a.bv1_shift + self.n]
        if w.shape[1] < self.n:
            w = np.pad(w, ((0, 0), (0, self.n - w.shape[1])))
        audio = self.tf(self.spec(torch.from_numpy(np.ascontiguousarray(w))))
        d = np.nan_to_num(np.load(os.path.join(self.root, r["depth path"])).astype(np.float32)) / 1000
        d[(d < 0) | (d >= 11.99)] = 0.0
        d = torch.from_numpy(d)[None]
        if d.shape[-1] != 256:
            d = torch.nn.functional.interpolate(d[None], size=(256, 256), mode="bilinear", align_corners=False)[0]
        return audio, d / MAX_D


bv1_train = None
if a.add_bv1:
    assert a.dataset == "bv2" and not a.holdout, "--add_bv1 is for Paris training"
    bv1_train = BV1asParis(a.add_bv1, "train.csv")
    print(f"joint training: Berkeley train {len(bv1_train)} samples, {a.bv1_ratio:g} per Paris sample each epoch")

ckpt_path = os.path.join(a.out, "last.pt")
best_path = os.path.join(a.out, "best.pt")  # weights from the epoch with the highest validation d1
hist_path = os.path.join(a.out, "history.json")
start, history = 1, []
if os.path.exists(ckpt_path):
    ck = torch.load(ckpt_path, map_location=device)
    core.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"])
    start, history = ck["epoch"] + 1, ck["history"]
    if ema_core is not None:
        ema_core.load_state_dict(ck.get("ema", ck["model"]))
        ema_steps = ck.get("ema_steps", 0)
    if pupil is not None:
        pupil.load_state_dict(ck["pupil"])
    if sched is not None:
        for _ in range(ck["epoch"]):
            sched.step()
    print(f"resumed from epoch {ck['epoch']}")
best_d1 = max([h["val_d1"] for h in history], default=-1.0)

if not a.test_only:
    with open(os.path.join(a.out, "settings.json"), "w") as f:
        json.dump(vars(a), f, indent=2)
    t_start = time.time()
    for epoch in range(start, a.epochs + 1):
        net.train()
        t0, losses, pulls = time.time(), [], []
        epoch_set = train_set
        if bv1_train is not None:  # a fresh random Berkeley draw each epoch
            k = min(len(bv1_train), int(a.bv1_ratio * len(train_set)))
            pick_b = np.random.default_rng(a.seed * 1000 + epoch).choice(len(bv1_train), k, replace=False)
            epoch_set = torch.utils.data.ConcatDataset([train_set, Subset(bv1_train, pick_b.tolist())])
        for audio, gt, *extra in loader(epoch_set, shuffle=True, epoch=epoch):
            code = extra[0].to(device) if extra else None  # the teacher's code: normal and mirrored
            goal = extra[1].to(device) if len(extra) > 1 else None  # its odds, packed (odds.py)
            if a.two_rooms:
                audio, gt = audio.to(device), gt.to(device)
                both, other = torch.rand(len(gt), 1, 1, 1, device=device) < a.two_rooms, torch.randperm(len(gt), device=device)
                pairs = audio.unflatten(1, (ECHOES, 2))
                audio = torch.where(both, sound.lay_over(pairs, pairs[other], SOUND["forms"]), pairs).flatten(1, 2)
                gt = torch.where(both, torch.where((gt > 0) & (gt[other] > 0), torch.minimum(gt, gt[other]), 0.0), gt)
            audio, gt = ready(audio), gt.to(device)
            if a.skip_holes:
                near_hole = nn.functional.max_pool2d((gt == 0).float(), 2 * a.skip_holes + 1, 1, a.skip_holes) > 0
                if epoch == 1 and not losses:
                    print(f"next to a hole, so left out: {100 * float((near_hole & (gt > 0)).sum() / (gt > 0).sum()):.0f}% of the known pixels of the first batch")
                gt = gt.masked_fill(near_hole, 0)
            if a.mirror_aug:  # mirrored room = swapped ears + flipped depth (confirmed by the ear swap probe)
                m = torch.rand(audio.shape[0], device=device) < 0.5
                audio[m] = mirror(audio[m])
                gt[m] = torch.flip(gt[m], dims=[-1])
            if code is not None:
                code = torch.where(m[:, None, None, None], code[:, 1], code[:, 0]) if a.mirror_aug else code[:, 0]
            if goal is not None and a.mirror_aug:
                goal[m] = torch.flip(goal[m], dims=[-1])
            if a.context:  # a quarter of the time no earlier echoes, as at the start of a stretch
                m = torch.rand(audio.shape[0], device=device) < 0.25
                audio[m] = now_only(audio[m])
            if a.stretch:
                size = torch.exp((2 * torch.rand(audio.shape[0], device=device) - 1) * np.log(a.stretch))
                size = torch.where(torch.rand(audio.shape[0], device=device) < 0.5, size, torch.ones_like(size))
                audio, gt = echo_model.stretch(audio, gt, size, T0, SCALE)
            if a.colour:
                curve = nn.functional.interpolate((0.5 if a.root else 1) * a.colour * torch.randn(audio.shape[0], 1, 6, device=device), size=audio.shape[-2], mode="linear", align_corners=True)
                louder = 10 ** (curve / 20)[..., None]
                audio[:, :LOUD] = audio[:, :LOUD] * louder  # the pictures of loudness only, not the delay between the ears
                if a.against_average:  # there 0 is the average loudness, not silence
                    zero = torch.cat([mean / sd for mean, sd in SOUND["place"][:len(VIEWS)]]).to(device) * SOUND["norm"][0][1]
                    audio[:, :LOUD] += zero * (louder - 1)
            if a.one_ear:  # that ear hears nothing, and there is no delay between the ears
                off, left = torch.rand(audio.shape[0], device=device) < a.one_ear, torch.rand(audio.shape[0], device=device) < 0.5
                ears = LOUD
                for ear, gone in ((0, off & left), (1, off & ~left)):
                    audio[:, ear:ears:2] = audio[:, ear:ears:2].masked_fill(gone[:, None, None, None], 0.0)
                audio[:, ears:len(pick)] = audio[:, ears:len(pick)].masked_fill(off[:, None, None, None], 0.0)
            if a.freq_mask:  # SpecAugment style: hide one random frequency band per sample
                F = audio.shape[-2]
                width = torch.randint(0, a.freq_mask + 1, (audio.shape[0], 1), device=device)
                start = (torch.rand(audio.shape[0], 1, device=device) * (F - width)).long()
                rows = torch.arange(F, device=device)[None]
                band = (rows >= start) & (rows < start + width)
                audio[:, :SEEN] = audio[:, :SEEN].masked_fill(band[:, None, :, None], 0.0)
            if a.time_mask:  # the same for one random stretch of time
                T = audio.shape[-1]
                width = torch.randint(0, a.time_mask + 1, (audio.shape[0], 1), device=device)
                start = (torch.rand(audio.shape[0], 1, device=device) * (T - width)).long()
                cols = torch.arange(T, device=device)[None]
                band = (cols >= start) & (cols < start + width)
                audio[:, :SEEN] = audio[:, :SEEN].masked_fill(band[:, None, None, :], 0.0)
            if a.mixup:
                part, other = np.random.beta(a.mixup, a.mixup), torch.randperm(audio.shape[0], device=device)
                audio = part * audio + (1 - part) * audio[other]
            if a.cosine_time:
                gone = min((time.time() - t_start) / 60 / a.max_minutes, 1.0)
                for g, top in zip(opt.param_groups, top_lr):
                    g["lr"] = top * (0.01 + 0.99 * (1 + np.cos(np.pi * gone)) / 2)
            opt.zero_grad()
            with short_numbers():
                pred, own_code = (net(audio), None) if code is None or pupil is not None else net(audio, with_code=True)
            pred = pred.float()
            mask = gt != 0
            if a.bins:
                def miss(odds):
                    q = odds_loss(odds, gt * MAX_D, MAX_D, a.label_sd)
                    return part * q + (1 - part) * odds_loss(odds, gt[other] * MAX_D, MAX_D, a.label_sd) if a.mixup else q
                loss = miss(pred)
                if a.outline:  # the picture that the walls alone give
                    loss = loss + a.outline_w * miss(nn.functional.interpolate(net.beam.drawn.float(), size=gt.shape[-2:], mode="bilinear", align_corners=False))
                if a.few_walls:
                    loss = loss + a.few_walls * net.beam.outline.sure.sum((1, 2)).mean()
                if a.outside:
                    loss = loss + a.outside * echo_model.share_outside(pred, gt * MAX_D, MAX_D)
                if goal is not None:  # how far the odds are from the teacher's, at 32 x 32 places
                    q = (goal.float() / 255) ** 2
                    q = (q / q.sum(1, keepdim=True).clamp(min=1e-9)).clamp(min=1e-9)
                    loss = (1 - a.teacher_odds) * loss + a.teacher_odds * (q * (q.log() - pred[..., 4::8, 4::8].log_softmax(1))).sum(1).mean()
                if code is not None:
                    if pupil is not None:
                        own_code = pupil(*net.beam.known)
                    pull = echo_model.match(own_code, code)
                    pulls.append(pull.item())
                    loss = loss + a.match_w * pull
            elif a.loss == "log":  # relative error: 1 m off at 2 m costs as much as 5 m off at 10 m
                loss = l1(torch.log(pred[mask].clamp(min=1e-4)), torch.log(gt[mask]))
            else:
                loss = l1(pred[mask], gt[mask])  # same masked L1 loss as the authors
            if a.grad_w:  # edge loss on the same scale as the depth loss (log depth if --loss log)
                if a.loss == "log":
                    one = torch.ones_like(gt)
                    lp, lg = torch.log(torch.where(mask, pred.clamp(min=1e-4), one)), torch.log(torch.where(mask, gt, one))
                    loss = loss + a.grad_w * grad_loss(lp, lg, mask)
                else:
                    loss = loss + a.grad_w * grad_loss(pred, gt, mask)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if ema_core is not None:
                ema_update()
            losses.append(loss.item())
        assert np.isfinite(losses).all(), "the loss is no longer a number"
        if sched is not None:
            sched.step()
        val = evaluate(val_set, model=ema_net if a.ema else None)
        row = dict(epoch=epoch, train_loss=float(np.mean(losses)), seconds=round(time.time() - t0, 1),
                   **{f"val_{k}": float(v) for k, v in val.items()})
        history.append(row)
        print(f"epoch {epoch:3d}  loss {row['train_loss']:.4f}  val rmse {val['rmse']:.3f}  "
              f"rel {val['rel']:.3f}  d1 {val['d1']:.3f}  ({row['seconds']}s)" + (f"  distance to the teacher {np.mean(pulls):.3f}" if pulls else ""), flush=True)
        torch.save(dict(model=core.state_dict(), optimizer=opt.state_dict(), epoch=epoch,
                        history=history, **({"pupil": pupil.state_dict()} if pupil is not None else {}), **({"ema": ema_core.state_dict(), "ema_steps": ema_steps} if ema_core is not None else {})), ckpt_path + ".tmp")
        os.replace(ckpt_path + ".tmp", ckpt_path)  # never leaves a half-written checkpoint
        if val["d1"] > best_d1:  # model choice uses validation data only, never test
            best_d1 = val["d1"]
            torch.save(dict(model=(ema_core if a.ema else core).state_dict(), epoch=epoch, val={k: float(v) for k, v in val.items()}), best_path + ".tmp")
            os.replace(best_path + ".tmp", best_path)
        with open(hist_path, "w") as f:
            json.dump(history, f, indent=1)
        if a.patience and epoch - max(history, key=lambda h: h["val_d1"])["epoch"] >= a.patience:
            print(f"validation d1 has not improved for {a.patience} epochs, stopping training", flush=True)
            break
        if a.max_minutes and (time.time() - t_start) / 60 > a.max_minutes:
            print(f"time limit of {a.max_minutes} min reached after epoch {epoch}, stopping training", flush=True)
            break

    if a.find_ears:
        print("the ears sit {:.2f} m below and {:.2f} m ahead of the camera, as far as the sound tells".format(*(4 * net.beam.ears).tolist()))
    if a.meet:
        print(f"the picture of --meet fits best with ears that are {100 * net.beam.agree.ears.item():.1f} cm apart, and with echoes that come {100 * net.beam.agree.late.item():.1f} cm late")
    if device == "cuda":
        print(f"most GPU memory used: {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB")

def save(parts, name):
    """Write a list of arrays into one .npy file, piece by piece: together in memory they would need twice the space."""
    out = np.lib.format.open_memmap(os.path.join(a.out, name + ".npy"), "w+", parts[0].dtype, (sum(len(q) for q in parts), *parts[0].shape[1:]))
    n = 0
    while parts:
        q = parts.pop(0)
        out[n:n + len(q)] = q
        n += len(q)
    out.flush()


# ---- final scores on test ----
if a.ema:  # "last epoch" = the averaged weights at the end
    core.load_state_dict(ema_core.state_dict())
rows = {}
name = "beam layer alone" if a.arch == "beam" else f"U-Net ({a.channels})" + ", beam layer" * a.beam if not own_net else {"echo": "ask the sound", "photo": "sees the photo", "depth": "sees the depth"}[a.input]
for tag, ds in test_sets.items():
    rows[f"{name}, last epoch{tag}"] = evaluate(ds)
if os.path.exists(best_path):
    bk = torch.load(best_path, map_location=device)
    core.load_state_dict(bk["model"])
    name = f"{name}, best val epoch {bk['epoch']}"
    if a.average and ema_steps:
        ways = [(name, bk["model"]), ("  average of the end of the training", {k: v.clone() for k, v in ema_core.state_dict().items()})]
        for_val = []
        for _, weights in ways:
            core.load_state_dict(weights)
            for_val.append(float(evaluate(val_set, tta=a.tta)["d1"]))
        print(f"validation d1{' with mirror' * a.tta}: best epoch {for_val[0]:.4f}, average of the end of the training {for_val[1]:.4f}. The better one is saved", flush=True)
        better = int(for_val[1] > for_val[0])
        core.load_state_dict(ways[1 - better][1])  # first the scores of the other one
        for tag, ds in test_sets.items():
            rows[f"{ways[1 - better][0]}{tag}"] = evaluate(ds)
            if a.tta:
                rows[f"{ways[1 - better][0]}{tag}, mirror TTA"] = evaluate(ds, tta=True)
        name, bk["model"] = ways[better]
        core.load_state_dict(bk["model"])
        if better:
            torch.save(bk, best_path)
    for tag, ds in test_sets.items():
        keep = [] if a.save_preds else None
        odds = [] if a.save_preds and a.bins else None
        rows[f"{name}{tag}"] = evaluate(ds, keep=keep, odds=odds)
        if keep is not None:
            save(keep, f"test_preds{tag.replace(' ', '_').replace(',', '')}")
        if odds is not None:
            save(odds, f"test_odds{tag.replace(' ', '_').replace(',', '')}")
        if a.bins:
            for how in ("median", "average"):
                rows[f"  same odds, {how}{tag}"] = evaluate(ds, how=how)
        if a.tta:
            odds = [] if odds is not None else None
            rows[f"{name}{tag}, mirror TTA"] = evaluate(ds, tta=True, odds=odds)
            if odds is not None:
                save(odds, f"test_odds_mirror{tag.replace(' ', '_').replace(',', '')}")
        if a.context:
            rows[f"  earlier echoes taken away{tag}"] = evaluate(ds, alone=True)
    if a.outline and a.save_preds:  # for every test recording: how sure is the network about every possible wall? 24 directions (0 = ahead, then to the right), floor and ceiling
        sure = []
        with torch.no_grad():
            for audio, *_ in loader(test_set, shuffle=False):
                for part in ready(audio).split(16):
                    with short_numbers():
                        core(part)
                        one = core.beam.outline.sure
                        if a.tta:  # averaged with the mirrored room, turned back
                            core(mirror(part))
                            other = core.beam.outline.sure
                            one = (one + torch.cat([other[:, :1], other[:, 1:24].flip(1), other[:, 24:]], 1)) / 2
                    sure.append(one.half().cpu().numpy())
        np.save(os.path.join(a.out, "test_walls.npy"), np.concatenate(sure))
    norms = [m for m in core.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if a.adapt and norms and not a.context:
        for tag, ds in test_sets.items():
            core.eval()
            for m in norms:
                m.reset_running_stats(); m.momentum = None; m.train()  # None: plain average over all batches
            with torch.no_grad():
                for audio, *_ in loader(ds, shuffle=True):
                    x = ready(audio)
                    for part in (x, mirror(x)) if a.channels == "both" else (x,):
                        if len(part) > 1:
                            with short_numbers():
                                core(part)
            rows[f"  listened to the new place first{tag}"] = evaluate(ds)
            if a.tta:
                rows[f"  listened to the new place first{tag}, mirror TTA"] = evaluate(ds, tta=True)
        core.load_state_dict(bk["model"])
    if a.save_preds:  # validation predictions, so ensembles can be chosen without looking at the test set
        keep, odds = [], [] if a.bins else None
        evaluate(val_set, keep=keep, odds=odds)
        save(keep, "val_preds")
        if odds is not None:
            save(odds, "val_odds")
        if odds is not None and a.tta:
            odds = []
            evaluate(val_set, tta=True, odds=odds)
            save(odds, "val_odds_mirror")
if a.shuffle_audio and not a.holdout:  # same weights as the row above, but every sample hears audio from another location
    rows[f"{name}, wrong audio"] = evaluate(SwapAudio(test_set, wrong_audio_perm(test_set, a.seed)))

# no-audio dummy on the same samples: median training depth per pixel (best constant for L1)
full_train = train_set if isinstance(train_set, Cached) else BatvisionV2Dataset(cfg, "train.csv", location_blacklist=seen)
train_idx = overfit_idx if a.overfit else range(len(full_train))
if len(train_idx) > 5000:  # BV1: a random 5,000 training maps give the same median and fit in memory
    train_idx = np.random.default_rng(0).choice(len(full_train), 5000, replace=False)
train_maps = np.stack([full_train[i][1][0].numpy() for i in train_idx])
valid = np.where(train_maps > 0, train_maps, np.nan)
dummies = {"median map": np.nan_to_num(np.nanmedian(valid, axis=0), nan=np.nanmedian(valid))}
if a.bins:  # the same advantage for the dummy: per pixel the likeliest distance over all training maps
    share = torch.zeros(1, a.bins, *train_maps.shape[1:])
    step = np.log(MAX_D / NEAR) / a.bins
    for t in torch.from_numpy(train_maps):
        k = (torch.log((t * MAX_D).clamp(min=NEAR) / NEAR) / step).long().clamp(0, a.bins - 1)
        share[0].scatter_add_(0, k[None], (t > 0).float()[None])
    dummies["likeliest map"] = (decide(share / share.sum(1, keepdim=True).clamp(min=1), MAX_D) / MAX_D)[0, 0].numpy()
for tag, ds in test_sets.items():
    if a.overfit:
        ds = test_set
    for kind, fixed_map in dummies.items():
        dummy = [compute_errors(ds[i][1][0].numpy() * MAX_D, fixed_map * MAX_D) for i in range(len(ds))]
        m = np.array(dummy).mean(0)
        rows[f"dummy: {kind}{tag}"] = dict(rel=m[0], rmse=m[1], d1=m[2], d2=m[3], d3=m[4], log10=m[5], mae=m[6])

table = pd.DataFrame(rows).T[["rmse", "rel", "log10", "d1", "d2", "d3"]].round(3)

print(table.to_string())
table.to_csv(os.path.join(a.out, "test_results.csv"))
