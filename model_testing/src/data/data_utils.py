"""
Data utilities for loading and processing bird sound spectrograms.
This module handles data loading, train/test splitting, and PyTorch data generation.
"""

import numpy as np
import os
import json
import csv
import torch
from torch.utils.data import Dataset, DataLoader as TorchDataLoader, WeightedRandomSampler
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from scipy.stats import boxcox
from scipy.ndimage import label
from .normalizer import (
    embed_foreground_in_background,
    generate_spectrogram_combinations,
    get_background_spectrogram,
    normalize_spectrogram,
    split_spectrogram_components,
)
from .reverberator import apply_reverb, apply_foreground_reverb

# NOTE: get_background_spectrogram is implemented ONCE in normalizer.py and merely
# re-exported here, because SpectrogramDataset's --background-prob path historically
# resolves it from this module's namespace. There is intentionally no second copy.


class DataLoader:
    """Handles loading and splitting of spectrogram data."""
    
    def __init__(self, folder, noise_folder=None):
        """
        Initialize DataLoader.
        
        Args:
            folder: Path to folder containing labels.json and data/
            noise_folder: Optional path to folder containing noise data (if different from folder)
        """
        self.folder = folder
        self.noise_folder = noise_folder if noise_folder else folder
        
    def load_data(self, use_multilabel=True, validation_share=0.2):
        """
        Load files and labels from standardized JSON format.
        
        Args:
            use_multilabel: If True, return multi-label vectors; if False, return single-label vectors
            validation_share: Fraction of data to use for validation
        
        Returns:
            Dictionary containing all loaded data
        """
        labels_file = os.path.join(self.folder, "labels.json")
        data_folder = os.path.join(self.folder, "data")
        
        if not os.path.exists(labels_file):
            raise FileNotFoundError(f"Labels file not found: {labels_file}")
        
        with open(labels_file, 'r') as f:
            label_data = json.load(f)
        
        if 'categories' in label_data:
            categories = label_data['categories']
        elif 'species_list' in label_data:
            categories = label_data['species_list']
        else:
            raise KeyError(f"Neither 'categories' nor 'species_list' found in {labels_file}. Available keys: {list(label_data.keys())}")
        
        filenames = []
        labels = []
        
        # Create category to index mapping
        category_to_idx = {category: idx for idx, category in enumerate(categories)}

        source_files = []
        files_checked = 0
        files_found = 0
        for file_info in label_data['files']:
            filename = file_info['filename']
            file_path = os.path.join(data_folder, filename)
            files_checked += 1

            if os.path.exists(file_path):
                files_found += 1
                filenames.append(file_path)
                source_files.append(file_info.get('source_file'))

                if use_multilabel:
                    label_vector = [0.0] * len(categories)
                    if 'class_names' in file_info:
                        for class_name in file_info['class_names']:
                            if class_name in category_to_idx:
                                label_vector[category_to_idx[class_name]] = 1.0
                    labels.append(label_vector)
        
        # Load noise data if available
        noise_filenames = self._load_noise_data()
        
        labels = np.array(labels, dtype=np.float32)
        mode_str = "multi-label" if use_multilabel else "single-label"
        
        if len(filenames) == 0:
            raise ValueError(
                f"No data files found in {self.folder}.\n"
                f"  Labels file: {labels_file}\n"
                f"  Data folder: {data_folder}\n"
                f"  Files in labels.json: {files_checked}\n"
                f"  Files found on disk: {files_found}\n"
                f"Check that labels.json exists and that .npy files exist in data/ folder."
            )
        
        if len(labels.shape) == 1 or labels.shape[0] == 0:
            raise ValueError(f"No valid labels loaded from {self.folder}. Found {len(filenames)} files but labels array is empty.")
        
        print(f"Loaded {mode_str} data: {len(filenames)} files, {labels.shape[1]} classes")
        
        split_data = self.split_data(
            filenames, labels, noise_filenames, validation_share
        )
        
        # Get class names with proper mapping
        class_names = self._get_class_names(categories)
        
        # Combine all data into a single dictionary
        data = {
            'train_filenames': split_data[0],
            'train_labels': split_data[1],
            'test_filenames': split_data[2],
            'test_labels': split_data[3],
            'train_noise_filenames': split_data[4],
            'test_noise_filenames': split_data[5],
            'categories': categories,
            'class_names': class_names,
            'nclasses': len(categories)
        }
        
        return data

    def load_data_with_validation(self, validation_folder):
        """Load explicit training and validation datasets without resplitting."""
        from model_testing.src.data.data_pipeline import get_doc_recording_group

        def recording_groups(folder):
            with open(os.path.join(folder, 'labels.json')) as handle:
                manifest = json.load(handle)
            groups = set()
            filenames = set()
            for entry in manifest['files']:
                name = entry['filename']
                if os.path.basename(name) != name or name in filenames:
                    raise ValueError(f"Invalid or duplicate sample filename in {folder}: {name}")
                filenames.add(name)
                if not set(entry['class_names']).issubset(manifest['categories']):
                    raise ValueError(f"Sample labels missing from categories in {folder}: {name}")
                source = entry.get('source_file')
                if not source or not os.path.isabs(source):
                    raise ValueError(f"Absolute source_file required for explicit validation: {folder}")
                path = os.path.realpath(source)
                if any(name in path for name in (
                    'DOC_001_Tier1', 'DOC_002_DuncanBayParinga', 'DOC_003_XenoCanto'
                )):
                    group = get_doc_recording_group(path)
                else:
                    group = path
                groups.add(group)
                sample = os.path.join(folder, 'data', name)
                if not os.path.isfile(sample):
                    raise FileNotFoundError(f"Missing spectrogram: {sample}")
            return manifest, groups

        train_manifest, train_groups = recording_groups(self.folder)
        val_manifest, val_groups = recording_groups(validation_folder)
        overlap = train_groups & val_groups
        if overlap:
            raise ValueError(f"Training and validation recording groups overlap: {sorted(overlap)[:5]}")
        if not train_manifest.get('spectrogram_config') or not val_manifest.get('spectrogram_config'):
            raise ValueError("Training and validation spectrogram configurations are required")
        if train_manifest['spectrogram_config'] != val_manifest['spectrogram_config']:
            raise ValueError("Training and validation spectrogram configurations differ")
        if train_manifest['categories'] != val_manifest['categories']:
            raise ValueError("Training and validation categories must match in the same order")
        train = self.load_data(use_multilabel=True, validation_share=0.0)
        validation = DataLoader(validation_folder).load_data(use_multilabel=True, validation_share=0.0)
        train['test_filenames'] = validation['train_filenames']
        train['test_labels'] = validation['train_labels']
        train['test_noise_filenames'] = []
        print(f"Using explicit validation: {len(train['test_filenames'])} files from {validation_folder}")
        return train
    
    def _load_noise_data(self):
        """Load noise data if available."""
        noise_filenames = []
        noise_labels_file = os.path.join(self.noise_folder, "labels.json")
        
        if os.path.exists(noise_labels_file):
            with open(noise_labels_file, 'r') as f:
                noise_data = json.load(f)
            
            data_folder = os.path.join(self.noise_folder, "data")
            for file_info in noise_data['files']:
                filename = file_info['filename']
                file_path = os.path.join(data_folder, filename)
                if os.path.exists(file_path):
                    noise_filenames.append(file_path)
            print(f"Loaded {len(noise_filenames)} noise files from {self.noise_folder}")
        else:
            print(f"No noise data found in {self.noise_folder}")
        
        return noise_filenames
    
    def split_data(self, filenames, labels, noise_filenames, validation_share):
        """Split data into training and test sets using random split."""
        
        # Handle case where validation is disabled (validation_share == 0)
        if validation_share == 0.0 or validation_share is None:
            print(f"Validation disabled: using all {len(filenames)} files for training")
            return (filenames, labels, [], np.array([]), noise_filenames, [])
        
        # Simple random split
        train_filenames, test_filenames, train_labels, test_labels = train_test_split(
            filenames, labels, test_size=validation_share, random_state=42
        )
        
        # Split noise data if available (for augmentation)
        train_noise_filenames, test_noise_filenames = None, None
        if noise_filenames and len(noise_filenames) > 0:
            train_noise_size = int(len(noise_filenames) * (1 - validation_share))
            train_noise_filenames = noise_filenames[:train_noise_size]
            test_noise_filenames = noise_filenames[train_noise_size:]
            print(f"Split noise data for augmentation: {len(train_noise_filenames)} training and {len(test_noise_filenames)} validation noise files")
        
        print(f"Split data: {len(train_filenames)} training and {len(test_filenames)} validation files")
        return train_filenames, train_labels, test_filenames, test_labels, train_noise_filenames, test_noise_filenames
    
    def _get_class_names(self, categories, name_mapping_path="data/DOC_bird_naming_map.csv"):
        """Get human-readable class names."""
        class_names = []
        name_mapping = {}
        
        # Load bird name mapping if it exists
        if os.path.exists(name_mapping_path):
            name_mapping = self._load_bird_name_mapping(name_mapping_path)
        
        for category_code in categories:
            # If we have a mapping from eBird code to common name, use it
            if category_code in name_mapping:
                class_names.append(name_mapping[category_code])
            else:
                # Use category code as-is, replacing underscores with spaces
                class_names.append(category_code.replace('_', ' '))
        
        return class_names
    
    def _load_bird_name_mapping(self, csv_path):
        """Load the bird name mapping from CSV file."""
        try:
            ebird_to_common = {}
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    ebird_to_common[row['eBird']] = row['CommonName']
            return ebird_to_common
        except Exception as e:
            print(f"Warning: Could not load bird name mapping from {csv_path}: {e}")
            return {}


class SpectrogramDataset(Dataset):
    """PyTorch Dataset for loading and augmenting spectrogram data.
    
    The spectrograms are stored in linear domain. Log transformation and noise mixing
    are applied on-the-fly during training for maximum flexibility.
    """
    
    def __init__(self, filenames, labels, img_height, img_width, channels=1,
                 cropping_mode="center", noise_filenames=None, noise_ratio=0.3, noise_max_gain=4.0,
                 spec_transform="Log", training=True, width_downsizing=None, bg_subtract=False,
                 apply_reverb=False, reverb_prob=0.5, reverb_decay_range=(0.15, 0.6),
                 reverb_delay_range=(2, 40), reverb_threshold=2.5, use_temporal_roll=True, noise_mode='full',
                 background_prob=0.0, ast_channel_dir=None, use_deltas=False, fg_bg_reconstruct=False,
                 context_embed=False):
        """
        Initialize SpectrogramDataset.
        
        Args:
            filenames: List of file paths
            labels: Array of labels
            img_height: Target image height
            img_width: Target image width  
            channels: Number of channels
            cropping_mode: How to crop images ('center' or 'random')
            noise_filenames: List of noise file paths for augmentation
            noise_ratio: Expected noise mixing ratio (samples uniformly from [0, min(2×noise_ratio, 1.0)], clipped to valid range)
            noise_max_gain: Cap on the gain applied to a noise clip when energy-matching it to the
                bird sample (prevents near-silent noise clips from being amplified without bound)
            spec_transform: Transform to apply ("Log", "PCEN", "Box-Cox", "Sigmoid", None)
            training: Whether this is training data (affects augmentation)
            width_downsizing: Stride for width downsampling (e.g., 4 means [:, ::4])
            bg_subtract: Whether to apply background subtraction (independent)
            apply_reverb: Whether to apply reverberation to loud noises (independent)
            reverb_prob: Probability of applying reverb to a given training sample when apply_reverb=True
            reverb_decay_range: (min, max) reverb decay/gain, sampled uniformly per sample
            reverb_delay_range: (min, max) mean echo delay in spectrogram frames, sampled uniformly per sample
            reverb_threshold: Z-score above which a time-frequency cell counts as "loud" and reverberates
            use_temporal_roll: If True, randomly shift spectrogram along time axis (circular) during training
            noise_mode: How to extract noise - 'full' (mix entire spectrogram), 'background' (extract quiet segments), 'both' (random 50/50)
            background_prob: Probability of replacing sample with its background spectrogram (zeros labels)
            fg_bg_reconstruct: Foreground/background cross-combination mode. Training:
                __getitem__ returns a list of 4 RAW linear-power variants
                [bgA+fgA, bgA+fgB, bgB+fgA, bgB+fgB] (B = a random partner sample),
                and FgBgSwapCollate combines a batch_size/4 group into a full batch
                with labels taken from the FOREGROUND of each combination.
                Evaluation (training=False): __getitem__ reconstructs the single
                spectrogram bg+fg of itself, deterministically (background mean fill
                instead of resampled noise), with NO cross-contamination from other
                samples. The reconstruction is not exact because the training-time
                background estimate adds randomness; eval uses the mean background.
        
        Note: For time axis, uses RANDOM SAMPLING (samples from per-frequency distribution)
        instead of zero-padding or tiling to avoid creating distinguishable artifacts.
        """
        self.filenames = filenames
        self.labels = torch.FloatTensor(labels)
        self.nclasses = len(labels[0])
        self.img_height = img_height
        self.img_width = img_width
        self.channels = channels
        self.cropping_mode = cropping_mode
        self.noise_filenames = noise_filenames if noise_filenames else []
        self.noise_ratio = noise_ratio if training else 0.0  # Expected noise ratio (samples from [0, 2×ratio])
        self.noise_max_gain = noise_max_gain
        self.spec_transform = spec_transform
        self.training = training
        self.width_downsizing = width_downsizing
        self.bg_subtract = bg_subtract
        self.apply_reverb = apply_reverb
        self.reverb_prob = reverb_prob
        self.reverb_decay_range = reverb_decay_range
        self.reverb_delay_range = reverb_delay_range
        self.reverb_threshold = reverb_threshold
        self.use_temporal_roll = use_temporal_roll if training else False  # Only roll during training
        self.noise_mode = noise_mode
        self.background_prob = background_prob if training else 0.0
        self.fg_bg_reconstruct = fg_bg_reconstruct
        self.context_embed = context_embed if training else False
        self.ast_channel_dir = ast_channel_dir
        self.use_deltas = use_deltas
        self.rng = np.random.RandomState(21390)
        
        # Cache noise data in memory (WAY faster than loading from disk every time)
        # Only cache if noise augmentation is actually enabled
        self.noise_cache = []
        if self.noise_filenames and (self.noise_ratio > 0 or self.context_embed):
            print(f"Loading {len(self.noise_filenames)} noise files into memory...")
            for noise_file in self.noise_filenames:
                noise_data = np.load(noise_file)
                if not np.isfinite(noise_data).all():
                    print(f"WARNING: Skipping noise file with NaN/Inf: {noise_file}")
                    continue
                self.noise_cache.append(noise_data)
            print(f"✓ Cached {len(self.noise_cache)} noise files in memory")
        
        # Calculate final dimensions after downsampling
        final_width = img_width // width_downsizing if width_downsizing else img_width
        
        # Calculate patch count (assuming patch size 16x16 for AST/ViT)
        patch_size = 16
        height_patches = img_height // patch_size
        width_patches = final_width // patch_size
        total_patches = height_patches * width_patches
        
        print(f"Dataset initialized with {len(self.filenames)} data files and {len(self.noise_filenames)} noise files")
        print(f"Spectrogram transform: {self.spec_transform}")
        if self.noise_ratio > 0:
            print(f"Training mode: {self.training} (expected noise ratio: {self.noise_ratio}, uniformly sampled [0, min({2*self.noise_ratio:.1f}, 1.0)], clipped)")
        else:
            print(f"Training mode: {self.training} (noise augmentation: disabled)")
        if width_downsizing:
            print(f"Width downsampling: stride={width_downsizing} ({img_width} -> {final_width})")
        if self.bg_subtract:
            print(f"Background subtraction: enabled")
        if self.apply_reverb:
            print(f"Reverberation augmentation: enabled (prob={self.reverb_prob}, "
                  f"decay={self.reverb_decay_range}, delay={self.reverb_delay_range} frames, "
                  f"threshold={self.reverb_threshold}sigma)")
        if self.background_prob > 0:
            print(f"⚡ Background replacement: {self.background_prob*100:.1f}% of samples replaced with background (labels zeroed)")
        if self.fg_bg_reconstruct:
            if self.training:
                print(f"⚡ FG/BG swap: each batch built from batch_size/4 samples x 4 bg/fg combinations "
                      f"(labels follow the FOREGROUND of each combination)")
            else:
                print(f"⚡ FG/BG reconstruct: deterministic self bg+fg reconstruction (eval, no cross-contamination)")
        print("Time-axis padding: random sampling from existing row values")
        print(f"Final image size: {img_height}x{final_width}")
        print(f"AST patches (16x16): {height_patches}x{width_patches} = {total_patches} total patches")
    
    def __len__(self):
        return len(self.filenames)
    
    def __getitem__(self, idx):
        # Load spectrogram data
        file_path = self.filenames[idx]
        try:
            data = np.load(file_path, allow_pickle=True)
        except Exception as e:
            raise ValueError(f"Failed to load spectrogram file {file_path}: {e}")
        
        # Robust NaN/Inf checking
        if not np.isfinite(data).all():
            nan_count = np.isnan(data).sum()
            inf_count = np.isinf(data).sum()
            raise ValueError(f"Invalid values in {file_path}: {nan_count} NaNs, {inf_count} Infs")
        
        # Check for extreme values that could cause numerical issues
        if np.abs(data).max() > 1e10:
            print(f"⚠️  WARNING: Extremely large values in {file_path} (max: {np.abs(data).max():.2e})")
        
        # Ensure data is 2D (H, W)
        while data.ndim > 2:
            data = np.squeeze(data)
        assert data.ndim == 2, f"Data should be 2D after squeeze, got {data.shape}"

        # Context embedding: place this clip's foreground at a random offset inside
        # a wide (img_width) real background, so training windows match continuous
        # field recordings instead of self-repetition padding. Falls through to the
        # normal transform/pad pipeline below (padding becomes a no-op at full width).
        if self.context_embed:
            data = self._embed_in_context(data)

        # FG/BG combination mode (skipped when context embedding already produced
        # a full-width sample)
        if self.fg_bg_reconstruct and not self.context_embed:
            if self.training:
                # Return 4 raw linear-power bg/fg variants for this sample:
                # [bgA+fgA, bgA+fgB, bgB+fgA, bgB+fgB] where B is a random partner
                # (no self-partner). The collate (FgBgSwapCollate) combines a
                # batch_size/4 group of these into a full batch, with labels taken
                # from the FOREGROUND of each combination. Return raw (pre-log,
                # pre-padding) variants because the partner differs per call and
                # combination widths vary; the collate runs the shared pipeline.
                partner_idx = idx
                if len(self.filenames) > 1:
                    while partner_idx == idx:
                        partner_idx = int(self.rng.randint(0, len(self.filenames)))
                partner = np.load(self.filenames[partner_idx])
                while partner.ndim > 2:
                    partner = np.squeeze(partner)
                # Reverb (when --apply-reverb is on) is applied to the FOREGROUND
                # component of each combination, before it is placed on a
                # background, so the echo tail trails onto the (possibly partner)
                # background. The whole-spectrogram reverb block below never runs
                # in this mode (this branch returns early); reverb_threshold is
                # unused here because the foreground mask is already exact.
                reverb_fn = None
                if self.apply_reverb and self.rng.rand() < self.reverb_prob:
                    delay_min, delay_max = self.reverb_delay_range
                    delay_mean = self.rng.randint(delay_min, delay_max + 1)
                    delay_std = delay_mean * self.rng.uniform(0.5, 1.5)
                    length = max(60, int(delay_max * 2))
                    decay = self.rng.uniform(*self.reverb_decay_range)
                    reverb_fn = lambda fg: apply_foreground_reverb(fg, delay_mean, delay_std, length, decay)
                combos = generate_spectrogram_combinations(data, partner, reverb_fn=reverb_fn)
                return ([np.asarray(c, dtype=np.float32) for c in combos], idx, partner_idx)
            else:
                # Evaluation: deterministic self-reconstruction (bg+fg of the SAME
                # spectrogram, background mean fill instead of resampled noise), no
                # cross-contamination from other samples.
                comp = split_spectrogram_components(data, stochastic=False)
                combined = comp['norm_bg'].copy()
                combined[comp['fg_mask']] += comp['fg_diff'][comp['fg_mask']]
                data = combined * (comp['true_sigma'] + 1e-8) + comp['true_mu']
                data = np.clip(data, 0, None).astype(np.float32)
                # fall through to the normal transform/padding pipeline below
        
        # Background replacement augmentation: replace with background spectrogram and zero labels
        replace_with_background = False
        if self.training and self.background_prob > 0 and self.rng.rand() < self.background_prob:
            data = get_background_spectrogram(data)
            replace_with_background = True

        # Noise mixing must happen in the raw power domain (before log transform).
        # Do not noise-mix all-zero-label (background) samples or background replacements.
        is_all_zero_label = bool((self.labels[idx].sum() == 0).item())
        if (self.training and not is_all_zero_label and not replace_with_background
                and len(self.noise_filenames) > 0 and self.noise_ratio > 0):
            data = self._mix_noise_2d(data)

        # Apply reverberation to the spectrogram
        if self.training and self.apply_reverb and self.rng.rand() < self.reverb_prob:
            delay_min, delay_max = self.reverb_delay_range
            delay_mean = self.rng.randint(delay_min, delay_max + 1)
            delay_std = delay_mean * self.rng.uniform(0.5, 1.5)
            length = max(60, int(delay_max * 2))
            decay = self.rng.uniform(*self.reverb_decay_range)
            data = apply_reverb(data, delay_mean, delay_std, length, decay, threshold=self.reverb_threshold)

        # Apply spectrogram transformation on the 2D raw data, before padding.
        # For LogMinMax, background subtraction must happen between the log step and
        # the min-max step: bg_subtract needs log-domain data where background has a
        # meaningful non-zero level.  After min-max normalization the background is
        # already mapped to 0, making bg_subtract a no-op.
        # For all other transforms, bg_subtract runs after the transform as before.
        if self.spec_transform == "LogMinMax" and self.bg_subtract:
            data = self.apply_spec_transform_log_only(data)
            data = normalize_spectrogram(data)
            data = self.apply_spec_transform_minmax_only(data)
        else:
            data = self.apply_spec_transform(data)
            if self.bg_subtract:
                data = normalize_spectrogram(data)

        # Pad to fixed size by sampling from existing values (per row/column), then add channel dim.
        x = self.apply_padding_and_add_channels(data)
        assert x.ndim == 3, f"After padding should be 3D (H,W,C), got {x.shape}"

        # Apply temporal roll (random circular shift along time axis) during training
        # shift_amount is tracked so the AST attention channel can be rolled identically.
        shift_amount = 0
        if self.use_temporal_roll and self.training:
            shift_amount = self.rng.randint(0, x.shape[1])
            x = np.roll(x, shift_amount, axis=1)

        x = self.apply_crop(x)
        assert x.ndim == 3, f"After crop should be 3D (H,W,C), got {x.shape}"

        # Apply width downsampling if specified
        if self.width_downsizing and self.width_downsizing > 1:
            x = x[:, ::self.width_downsizing, :]
            assert x.ndim == 3, f"After downsampling should be 3D (H,W,C), got {x.shape}"
        
        # SpecAugment (time/frequency masking) during training
        if self.training:
            x = self.apply_specaugment(x)
            assert x.ndim == 3, f"After specaugment should be 3D (H,W,C), got {x.shape}"

        # Delta channels: replace single-channel spectrogram with [spec, Δ, ΔΔ].
        # Deltas are computed on the log-transformed spectrogram (after all augmentation)
        # along the time axis, encoding rate-of-change rather than absolute magnitude.
        # This improves robustness to microphone response and recording-level differences.
        if self.use_deltas:
            spec_2d = x[:, :, 0]  # (H, W)
            delta = self._compute_delta(spec_2d)
            delta2 = self._compute_delta(delta)
            x = np.stack([spec_2d, delta, delta2], axis=-1)  # (H, W, 3)

        # Append pre-computed AST attention channel if configured.
        # The map was computed at (img_height, img_width); we apply the same temporal
        # roll used on the spectrogram so both channels stay spatially aligned.
        if self.ast_channel_dir is not None:
            basename = os.path.basename(file_path)
            attn_path = os.path.join(self.ast_channel_dir, basename)
            if os.path.exists(attn_path):
                attn = np.load(attn_path).astype(np.float32)  # (H, W)
                if attn.shape != (self.img_height, self.img_width):
                    from scipy.ndimage import zoom as _zoom
                    attn = _zoom(attn, (self.img_height / attn.shape[0],
                                       self.img_width / attn.shape[1]))
                if shift_amount != 0:
                    attn = np.roll(attn, shift_amount, axis=1)
                if self.width_downsizing and self.width_downsizing > 1:
                    attn = attn[:, ::self.width_downsizing]
            else:
                # Attention map not found for this file — use a silent zero channel
                # so the model can still train, just without the extra signal.
                w_final = (self.img_width // self.width_downsizing
                           if self.width_downsizing else self.img_width)
                attn = np.zeros((self.img_height, w_final), dtype=np.float32)
            x = np.concatenate([x, attn[:, :, np.newaxis]], axis=2)  # (H, W, 2)

        # Convert to tensor and ensure correct format: (C, H, W)
        x = torch.FloatTensor(x).permute(2, 0, 1)  # (H, W, C) -> (C, H, W)
        assert x.ndim == 3, f"After permute should be 3D (C,H,W), got {x.shape}"
        
        # Get label
        y = self.labels[idx]
        if replace_with_background:
            y = torch.zeros_like(y)
        
        return x, y

    def _embed_in_context(self, data):
        """Embed this sample's foreground into a wide real-background canvas.

        Background source: a random cached noise spectrogram (AviaNZ gaps /
        freefield) when available, otherwise a random partner clip's background
        (tiled to full width - benign for a roughly stationary noise floor).
        Reverb (when --apply-reverb is on) is applied to the foreground before
        placement, as in the fg/bg swap path.
        """
        if data.shape[1] >= self.img_width:
            return data

        reverb_fn = None
        if self.apply_reverb and self.rng.rand() < self.reverb_prob:
            delay_min, delay_max = self.reverb_delay_range
            delay_mean = self.rng.randint(delay_min, delay_max + 1)
            delay_std = delay_mean * self.rng.uniform(0.5, 1.5)
            length = max(60, int(delay_max * 2))
            decay = self.rng.uniform(*self.reverb_decay_range)
            reverb_fn = lambda fg: apply_foreground_reverb(fg, delay_mean, delay_std, length, decay)

        if self.noise_cache:
            bg = self.noise_cache[self.rng.randint(0, len(self.noise_cache))]
        elif len(self.filenames) > 1:
            partner_idx = self.rng.randint(0, len(self.filenames))
            bg = np.load(self.filenames[partner_idx])
            while bg.ndim > 2:
                bg = np.squeeze(bg)
        else:
            bg = data

        # Heights must match (same mel bin count); guard against odd inputs.
        if bg.shape[0] != data.shape[0]:
            bg = data
        return embed_foreground_in_background(data, bg, self.img_width, self.rng,
                                              reverb_fn=reverb_fn)

    def _process_loaded_raw(self, data):
        """The post-load transform pipeline shared by __getitem__ and FgBgSwapCollate:
        spec transform (+ optional bg_subtract) -> pad/add channels -> temporal roll ->
        crop -> width downsample -> SpecAugment -> delta channels -> AST attention
        channel -> (C,H,W) tensor.

        Args:
            data: 2D raw linear-power spectrogram (H, W), already loaded/squeezed.
        Returns:
            (x, shift_amount): x is a (C, H, W) float tensor; shift_amount is the
            temporal roll applied (0 when temporal roll is disabled / not training).
        """
        # Apply spectrogram transformation on the 2D raw data, before padding.
        # For LogMinMax, background subtraction must happen between the log step and
        # the min-max step: bg_subtract needs log-domain data where background has a
        # meaningful non-zero level.  After min-max normalization the background is
        # already mapped to 0, making bg_subtract a no-op.
        # For all other transforms, bg_subtract runs after the transform as before.
        if self.spec_transform == "LogMinMax" and self.bg_subtract:
            data = self.apply_spec_transform_log_only(data)
            data = normalize_spectrogram(data)
            data = self.apply_spec_transform_minmax_only(data)
        else:
            data = self.apply_spec_transform(data)
            if self.bg_subtract:
                data = normalize_spectrogram(data)

        # Pad to fixed size by sampling from existing values (per row/column), then add channel dim.
        x = self.apply_padding_and_add_channels(data)
        assert x.ndim == 3, f"After padding should be 3D (H,W,C), got {x.shape}"

        # Apply temporal roll (random circular shift along time axis) during training
        # shift_amount is tracked so the AST attention channel can be rolled identically.
        shift_amount = 0
        if self.use_temporal_roll and self.training:
            shift_amount = self.rng.randint(0, x.shape[1])
            x = np.roll(x, shift_amount, axis=1)

        x = self.apply_crop(x)
        assert x.ndim == 3, f"After crop should be 3D (H,W,C), got {x.shape}"

        # Apply width downsampling if specified
        if self.width_downsizing and self.width_downsizing > 1:
            x = x[:, ::self.width_downsizing, :]
            assert x.ndim == 3, f"After downsampling should be 3D (H,W,C), got {x.shape}"

        # SpecAugment (time/frequency masking) during training
        if self.training:
            x = self.apply_specaugment(x)
            assert x.ndim == 3, f"After specaugment should be 3D (H,W,C), got {x.shape}"

        # Delta channels: replace single-channel spectrogram with [spec, \u0394, \u0394\u0394].
        # Deltas are computed on the log-transformed spectrogram (after all augmentation)
        # along the time axis, encoding rate-of-change rather than absolute magnitude.
        # This improves robustness to microphone response and recording-level differences.
        if self.use_deltas:
            spec_2d = x[:, :, 0]  # (H, W)
            delta = self._compute_delta(spec_2d)
            delta2 = self._compute_delta(delta)
            x = np.stack([spec_2d, delta, delta2], axis=-1)  # (H, W, 3)

        # Convert to tensor and ensure correct format: (C, H, W)
        x = torch.FloatTensor(x).permute(2, 0, 1)  # (H, W, C) -> (C, H, W)
        assert x.ndim == 3, f"After permute should be 3D (C,H,W), got {x.shape}"
        return x, shift_amount

    def apply_spec_transform_log_only(self, sg):
        """First half of LogMinMax: log + top_db clamp, without the min-max step."""
        LOG_OFFSET = 1e-7
        TOP_DB_NATS = 18.4206
        sg = np.maximum(sg, 0.0)
        sg = np.log(sg + LOG_OFFSET)
        sg_max = sg.max()
        sg = np.maximum(sg, sg_max - TOP_DB_NATS)
        return sg

    def apply_spec_transform_minmax_only(self, sg):
        """Second half of LogMinMax: per-clip min-max normalization to [0, 1]."""
        sg_min = sg.min()
        sg_max = sg.max()
        if sg_max - sg_min > 1e-6:
            return (sg - sg_min) / (sg_max - sg_min)
        return np.zeros_like(sg)

    def apply_spec_transform(self, sg):
        """Apply spectrogram transformation (log, PCEN, etc.).
        
        Returns transformed spectrogram.
        For PCEN, implements Per-Channel Energy Normalization (arXiv 1607.05666, arXiv 1905.08352v2).
        """
        if self.spec_transform == "None" or self.spec_transform is None:
            return sg
        
        LOG_OFFSET = 1e-7
        
        if self.spec_transform == "Log":
            sg = np.maximum(sg, 0.0)
            sg_safe = sg + LOG_OFFSET
            return np.log(sg_safe)
        
        elif self.spec_transform == "PCEN":
            from scipy import signal
            # Per Channel Energy Normalisation (non-trained version) arXiv 1607.05666, arXiv 1905.08352v2
            gain = 0.8
            bias = 10
            power = 0.25
            t = 0.060
            eps = 1e-6
            
            fs = 16000
            hop_samples = int(0.010 * fs)
            s = 1 - np.exp(-hop_samples / (t * fs))
            
            sg_2d = sg[:, :, 0] if sg.ndim == 3 else sg
            M = signal.lfilter([s], [1, s-1], sg_2d, axis=1)
            smooth = (eps + M)**(-gain)
            pcen = (sg_2d * smooth + bias)**power - bias**power
            
            if sg.ndim == 3:
                result = np.zeros_like(sg)
                result[:, :, 0] = pcen
                return result
            return pcen
        
        elif self.spec_transform == "Box-Cox":
            # boxcox already imported from scipy.stats at top of file
            size = sg.shape
            sg_flat = np.maximum(sg.flatten() + LOG_OFFSET, 1e-10)
            lam = 0.5
            sg_transformed = boxcox(sg_flat, lam)
            return np.reshape(sg_transformed, size)

        elif self.spec_transform == "LogMinMax":
            # Kaytoo-style normalization: log → top_db clamp → per-clip min-max to [0,1].
            # top_db=80: crush everything more than 80 dB below the peak to the noise
            # floor.  In natural-log space 80 dB = 80*ln(10)/10 ≈ 18.42 nats.
            # This means zero-padded columns (log ≈ -16) map to ≈0 after normalization,
            # making them indistinguishable from the noise floor — same as Kaytoo.
            TOP_DB_NATS = 18.4206  # 80 * ln(10) / 10
            sg = np.maximum(sg, 0.0)
            sg = np.log(sg + LOG_OFFSET)
            sg_max = sg.max()
            sg = np.maximum(sg, sg_max - TOP_DB_NATS)
            sg_min = sg.min()
            if sg_max - sg_min > 1e-6:
                sg = (sg - sg_min) / (sg_max - sg_min)
            else:
                sg = np.zeros_like(sg)
            return sg

        else:
            print(f"Warning: Unknown transform {self.spec_transform}, using linear")
            return sg

    @staticmethod
    def _compute_delta(spec_2d, width=9):
        """Compute delta (first-order derivative) along the time axis.

        Uses the standard HTK/MFCC finite-difference formula with a context window
        of ±N frames.  Width=9 (N=4) matches the torchaudio default.

        Args:
            spec_2d: (H, W) float32 array — the spectrogram or previous delta.
            width:   Filter width (must be odd, ≥3).

        Returns:
            delta: (H, W) float32 array.
        """
        from scipy.ndimage import convolve1d
        N = (width - 1) // 2
        denom = 2.0 * float(sum(k * k for k in range(1, N + 1)))
        kernel = np.arange(-N, N + 1, dtype=np.float32)
        return convolve1d(spec_2d.astype(np.float32), kernel / denom, axis=1, mode='nearest')

    def apply_padding_and_add_channels(self, array, is_noise=False):
        """Apply padding and ensure correct number of channels.

        Both axes are padded by randomly sampling (with replacement) from the
        existing values along that axis, instead of a constant fill. This avoids
        introducing an artificial block (e.g. all-zero) that background
        subtraction/normalization - which runs before padding, but must still work
        correctly on any spectrograms padded upstream of this call - could mistake
        for "the background".
        """
        if len(array.shape) == 2:
            array = np.expand_dims(array, axis=-1)

        h, w, c = array.shape

        # Frequency axis (height): pad by sampling from existing values per (column, channel)
        if h < self.img_height:
            pad_h = self.img_height - h
            indices = self.rng.randint(0, h, size=(pad_h, w, c))
            pad_block = np.take_along_axis(array, indices, axis=0)
            array = np.concatenate([array, pad_block], axis=0)

        # Time axis (width): pad by sampling from existing values per (row, channel)
        if w < self.img_width:
            pad_w = self.img_width - w
            indices = self.rng.randint(0, w, size=(array.shape[0], pad_w, c))
            pad_block = np.take_along_axis(array, indices, axis=1)
            array = np.concatenate([array, pad_block], axis=1)

        # Channel axis: pad with zeros if needed
        if c < self.channels:
            pad_c = self.channels - c
            array = np.concatenate([array, np.zeros((*array.shape[:2], pad_c))], axis=-1)
        elif c > self.channels:
            array = array[:, :, :self.channels]

        return array

    def _mix_noise_2d(self, bird_2d):
        """Mix noise into a raw power spectrogram (2D) before any log transform.

        Noise mixing must happen in the linear power domain: log(a*sig + b*noise)
        is not the same as a*log(sig) + b*log(noise).  This method is called on
        the raw 2D array before apply_spec_transform so the math is correct.
        """
        if not self.noise_cache or self.noise_ratio <= 0:
            return bird_2d

        actual_ratio = np.clip(self.noise_ratio, 0.0, 0.95)
        noise_2d = self.noise_cache[self.rng.randint(0, len(self.noise_cache))]

        h_sig, w_sig = bird_2d.shape
        h_n, w_n = noise_2d.shape

        # Align frequency axis: truncate or zero-pad
        if h_n > h_sig:
            noise_2d = noise_2d[:h_sig, :]
        elif h_n < h_sig:
            noise_2d = np.concatenate([noise_2d, np.zeros((h_sig - h_n, w_n))], axis=0)

        # Align time axis: random crop or tile
        if w_n >= w_sig:
            start = self.rng.randint(0, w_n - w_sig + 1)
            noise_2d = noise_2d[:, start:start + w_sig]
        else:
            reps = int(np.ceil(w_sig / w_n))
            noise_2d = np.tile(noise_2d, (1, reps))[:, :w_sig]

        bird_linear = np.maximum(bird_2d, 0.0)
        noise_linear = np.maximum(noise_2d, 0.0)

        bird_energy = np.sqrt(np.mean(bird_linear ** 2))
        noise_energy = np.sqrt(np.mean(noise_linear ** 2))
        if noise_energy > 1e-8:
            # Cap the gain: matching a near-silent noise clip's energy to a bird
            # sample's energy with NO limit can blow up the noise clip by orders
            # of magnitude (e.g. a "quiet" background clip mixed into a sample
            # with a loud call), which can overwhelm the real signal rather than
            # act as gentle background noise. Empirically this made noise-mixing
            # net-negative, so the gain is capped.
            energy_scale = np.clip(bird_energy / noise_energy, 0.0, self.noise_max_gain)
            noise_linear = noise_linear * energy_scale

        return (1.0 - actual_ratio) * bird_linear + actual_ratio * noise_linear

    def mix_with_noise(self, bird_spectrogram):
        """Mix bird spectrogram with noise spectrogram.
        
        Uses a fixed noise ratio for deterministic, interpretable augmentation:
        - noise_ratio=0.4 means 40% noise + 60% signal on every sample
        - noise_ratio capped at <1.0 to avoid pure noise (label-contradicting) samples
        
        Supports two modes:
        - 'full': Mix entire noise spectrogram (traditional approach)
        - 'background': Extract quiet segments from noise/training files (smart noise)
        - 'both': Randomly choose between full and background (50/50)
        """
        if not self.noise_cache or self.noise_ratio <= 0:
            return bird_spectrogram
        
        # Determine which mode to use
        use_background_mode = False
        if self.noise_mode == 'background':
            use_background_mode = True
        elif self.noise_mode == 'both':
            use_background_mode = self.rng.rand() < 0.5
        # else: mode is 'full', keep use_background_mode = False
        
        # Use fixed noise ratio directly (deterministic per sample)
        # Clamp to [0, 0.95] to prevent pure noise while allowing high-noise training
        actual_noise_ratio = np.clip(self.noise_ratio, 0.0, 0.95)
        
        # Use cached noise data (much faster than loading from disk!)
        noise_idx = self.rng.randint(0, len(self.noise_cache))
        noise_data = self.noise_cache[noise_idx]
        
        # Process noise with zero-padding for height, tiling for width
        noise_processed = self.apply_padding_and_add_channels(noise_data, is_noise=True)
        
        if use_background_mode:
            # BACKGROUND MODE: Extract quiet segments only
            # Get target dimensions from bird spectrogram
            target_width = bird_spectrogram.shape[1]
            
            # Extract background noise from quiet regions
            noise_cropped = self.extract_background_noise(
                noise_processed, 
                target_width, 
                quietest_percentile=20
            )
        else:
            # FULL MODE: Use entire noise spectrogram (traditional)
            # Apply random crop to noise (always random for noise)
            original_cropping_mode = self.cropping_mode
            self.cropping_mode = "random"
            noise_cropped = self.apply_crop(noise_processed)
            self.cropping_mode = original_cropping_mode
        
        # Apply width downsampling to noise if specified (to match bird spectrogram)
        if self.width_downsizing and self.width_downsizing > 1:
            noise_cropped = noise_cropped[:, ::self.width_downsizing, :]
        
        # Ensure positive values (magnitude spectrograms)
        bird_linear = np.maximum(bird_spectrogram, 0)
        noise_linear = np.maximum(noise_cropped, 0)
        
        # Scale noise to match bird's energy level (RMS-based scaling for volume matching)
        bird_energy = np.sqrt(np.mean(bird_linear**2))
        noise_energy = np.sqrt(np.mean(noise_linear**2))
        
        energy_scale = bird_energy / noise_energy
        noise_linear_scaled = noise_linear * energy_scale
        
        # Mix with randomly sampled ratio
        mixed_linear = (1.0 - actual_noise_ratio) * bird_linear + actual_noise_ratio * noise_linear_scaled
        
        return mixed_linear

    def apply_crop(self, array):
        h, w, c = array.shape
        assert self.cropping_mode in ["center", "random"]
        
        if self.cropping_mode == "center":
            start_row = (h - self.img_height) // 2 if h > self.img_height else 0
            start_col = (w - self.img_width) // 2 if w > self.img_width else 0
        elif self.cropping_mode == "random":
            start_row = self.rng.randint(0, h - self.img_height + 1) if h > self.img_height else 0
            start_col = self.rng.randint(0, w - self.img_width + 1) if w > self.img_width else 0
        
        return array[start_row:start_row + self.img_height, start_col:start_col + self.img_width]
    
    def extract_background_noise(self, source_spectrogram, target_width, quietest_percentile=20):
        """Extract background noise from quiet regions of a spectrogram.
        
        This identifies low-energy time columns (likely background/silence) and 
        extracts them to use as realistic noise augmentation.
        
        Args:
            source_spectrogram: Spectrogram to extract noise from (H, W, C)
            target_width: Target width for the output noise
            quietest_percentile: Percentile threshold for "quiet" columns (default: 20 = bottom 20%)
        
        Returns:
            Extracted background noise spectrogram (H, target_width, C)
        """
        h, w, c = source_spectrogram.shape
        
        # Remove channel dimension for energy calculation
        spec_2d = source_spectrogram[:, :, 0] if c == 1 else source_spectrogram.mean(axis=2)
        
        # Calculate energy per time column (sum over frequency axis)
        energy_per_column = spec_2d.sum(axis=0)  # Shape: (w,)
        
        # Find columns below energy threshold (quietest X%)
        threshold = np.percentile(energy_per_column, quietest_percentile)
        quiet_indices = np.where(energy_per_column <= threshold)[0]
        
        if len(quiet_indices) == 0:
            # Fallback: if no quiet columns found, use columns with minimum energy
            num_quiet = max(1, int(w * quietest_percentile / 100))
            quiet_indices = np.argsort(energy_per_column)[:num_quiet]
        
        # Strategy: Randomly sample from quiet columns with replacement
        # This creates more variety than simple tiling
        sampled_indices = self.rng.choice(quiet_indices, size=target_width, replace=True)
        
        # Extract columns
        background_noise = source_spectrogram[:, sampled_indices, :]  # (H, target_width, C)
        
        return background_noise

    def apply_specaugment(self, x):
        """Apply spectrogram augmentations: time stretch, frequency shift, and time/frequency masking.
        x is (H, W, C)
        
        Augmentations applied:
        1. Time stretching (horizontal resize with interpolation)
        2. Frequency shifting (vertical shift with wrapping)
        3. SpecAugment masking (time and frequency masks)
        """
        h, w, c = x.shape
        
        # 1. Time stretching (with 50% probability)
        if self.rng.rand() < 0.5:
            from model_testing.src.core import config
            from scipy.ndimage import zoom
            
            stretch_factor = self.rng.uniform(config.DEFAULT_TIME_STRETCH_RANGE[0], 
                                             config.DEFAULT_TIME_STRETCH_RANGE[1])
            
            # Stretch along time axis
            x_stretched = zoom(x, (1.0, stretch_factor, 1.0), order=1)
            
            # Ensure exact output width by cropping or padding
            stretched_w = x_stretched.shape[1]
            if stretched_w > w:
                start = (stretched_w - w) // 2
                x = x_stretched[:, start:start+w, :]
            elif stretched_w < w:
                pad = w - stretched_w
                pad_left = pad // 2
                pad_right = pad - pad_left
                x = np.pad(x_stretched, ((0, 0), (pad_left, pad_right), (0, 0)), mode='constant')
            else:
                x = x_stretched
            
            # Final safety check: ensure exact dimensions
            if x.shape[1] != w:
                x = x[:, :w, :]
        
        # 2. Frequency shifting (with 50% probability)
        if self.rng.rand() < 0.5:
            from model_testing.src.core import config
            freq_shift = self.rng.randint(config.DEFAULT_FREQ_SHIFT_RANGE[0], 
                                         config.DEFAULT_FREQ_SHIFT_RANGE[1] + 1)
            if freq_shift != 0:
                x = np.roll(x, freq_shift, axis=0)
        
        # 3. SpecAugment masking
        freq_mask_param = min(48, h)
        time_mask_param = min(192, max(1, int(0.2 * w)))
        nm = 2
        
        for _ in range(nm):
            # Frequency masking
            f = self.rng.randint(0, freq_mask_param + 1)
            if f > 0 and h - f > 0:
                f0 = self.rng.randint(0, h - f + 1)
                x[f0:f0 + f, :, :] = 0
            
            # Time masking
            t = self.rng.randint(0, time_mask_param + 1)
            if t > 0 and w - t > 0:
                t0 = self.rng.randint(0, w - t + 1)
                x[:, t0:t0 + t, :] = 0
        
        return x


def sparse_collate_fn(batch):
    """
    Custom collate function for sparse patch data.
    
    Batches the sparse patches from multiple samples.
    
    Args:
        batch: List of dicts with keys: patches, positions, mask, label
    
    Returns:
        Dictionary with batched tensors
    """
    patches_list = [item['patches'] for item in batch]  # List of (K, 16, 16)
    positions_list = [item['positions'] for item in batch]  # List of (K, 2)
    masks_list = [item['mask'] for item in batch]  # List of (K,)
    labels_list = [item['label'] for item in batch]  # List of label tensors
    
    # Stack into batches
    patches = torch.stack(patches_list, dim=0)  # (B, K, 16, 16)
    
    # Verify shape before adding channel dimension
    assert patches.dim() == 4, f"Expected 4D after stack, got {patches.dim()}D with shape {patches.shape}"
    
    # Add channel dimension: (B, K, 16, 16) -> (B, K, 1, 16, 16)
    B, K, H, W = patches.shape
    patches = patches.view(B, K, 1, H, W)
    
    positions = torch.stack(positions_list, dim=0)  # (B, K, 2)
    masks = torch.stack(masks_list, dim=0)  # (B, K)
    labels = torch.stack(labels_list, dim=0)  # (B, num_classes)
    
    return {
        'patches': patches,  # (B, K, 1, 16, 16)
        'positions': positions,  # (B, K, 2)
        'mask': masks,  # (B, K)
        'label': labels  # (B, num_classes)
    }


def create_data_loaders(data, batch_size, img_height, img_width, channels=1,
                       cropping_mode="center", noise_ratio=0.3, noise_max_gain=4.0, spec_transform=None,
                       num_workers=4, width_downsizing=None, mixup_alpha=0.0,
                       use_class_balancing=False, bg_subtract=False, apply_reverb=False,
                       reverb_prob=0.5, reverb_decay_range=(0.15, 0.6), reverb_delay_range=(2, 40),
                       reverb_threshold=2.5,
                       use_temporal_roll=True,
                       mixup_mode='mixup', noise_mode='full', background_prob=0.0,
                       ast_channel_dir=None, use_deltas=False, fg_bg_reconstruct=False,
                       union_mix_prob=0.0, context_embed=False):
    """
    Create PyTorch DataLoaders for training and validation.
    
    Args:
        data: Dictionary containing train/test filenames and labels
        batch_size: Batch size for training
        img_height: Target image height
        img_width: Target image width
        channels: Number of channels
        cropping_mode: How to crop images ('center' or 'random')
        noise_ratio: Expected noise mixing ratio (samples uniformly from [0, min(2×noise_ratio, 1.0)], clipped to valid range)
        spec_transform: Spectrogram transformation (None uses config default)
        num_workers: Number of workers for data loading
        width_downsizing: Stride for width downsampling (e.g., 4 means [:, ::4])
        mixup_alpha: Mixup alpha parameter (0 = disabled, 0.3-0.5 recommended)
        use_class_balancing: If True, balance classes using WeightedRandomSampler
        bg_subtract: If True, apply background subtraction to spectrograms
        apply_reverb: If True, apply reverberation augmentation to spectrograms
        use_temporal_roll: If True, randomly shift spectrogram along time axis (circular) during training
        mixup_mode: Augmentation mode when mixup_alpha > 0: 'mixup', 'cutmix', or 'both' (default: 'mixup')
        noise_mode: Noise extraction mode: 'full' (mix entire spectrogram), 'background' (extract quiet segments), 'both' (random 50/50)
        background_prob: Probability of replacing sample with background spectrogram and zeroing labels
        fg_bg_reconstruct: If True, each training batch is built from batch_size/4
            samples, each expanded into 4 bg/fg combinations (labels follow the
            foreground). Validation/eval uses deterministic self-reconstruction.
    
    Returns:
        tuple: (train_loader, val_loader)
    """
    
    # Use default from config if not specified
    if spec_transform is None:
        from model_testing.src.core import config
        spec_transform = config.DEFAULT_SPEC_TRANSFORM
    
    # Create datasets
    train_dataset = SpectrogramDataset(
        data['train_filenames'], data['train_labels'],
        img_height, img_width, channels, cropping_mode,
        noise_filenames=data['train_noise_filenames'],
        noise_ratio=noise_ratio,
        noise_max_gain=noise_max_gain,
        spec_transform=spec_transform,
        training=True,
        width_downsizing=width_downsizing,
        bg_subtract=bg_subtract,
        apply_reverb=apply_reverb,
        reverb_prob=reverb_prob,
        reverb_decay_range=reverb_decay_range,
        reverb_delay_range=reverb_delay_range,
        reverb_threshold=reverb_threshold,
        use_temporal_roll=use_temporal_roll,
        noise_mode=noise_mode,
        background_prob=background_prob,
        ast_channel_dir=ast_channel_dir,
        use_deltas=use_deltas,
        fg_bg_reconstruct=fg_bg_reconstruct,
        context_embed=context_embed,
    )

    # Only create validation dataset if validation data exists
    if len(data['test_filenames']) > 0:
        val_dataset = SpectrogramDataset(
            data['test_filenames'], data['test_labels'],
            img_height, img_width, channels, 'center',  # Always use center crop for validation
            noise_filenames=None,  # No noise for validation
            noise_ratio=0.0,
            spec_transform=spec_transform,
            training=False,
            width_downsizing=width_downsizing,
            bg_subtract=bg_subtract,
            apply_reverb=False,
            use_temporal_roll=False,  # Never roll validation data
            noise_mode='full',  # Not used (no noise in validation)
            background_prob=0.0,  # No background replacement for validation
            ast_channel_dir=ast_channel_dir,
            use_deltas=use_deltas,
            fg_bg_reconstruct=fg_bg_reconstruct,  # eval: deterministic self-reconstruction
        )
    else:
        val_dataset = None
    
    # Class balancing setup
    sampler = None
    shuffle_train = True
    
    if use_class_balancing:
        # Multi-label aware sampling: give each sample a weight based on whether it
        # has any bird label or not.  This directly counteracts the imbalance
        # introduced by background (all-zero) samples without requiring argmax
        # (which is meaningless for multi-label data).
        train_labels_array = np.array(data['train_labels'])
        is_labelled = train_labels_array.sum(axis=1) > 0  # True = has ≥1 bird class

        n_labelled = int(is_labelled.sum())
        n_background = int((~is_labelled).sum())
        n_total = len(is_labelled)

        if n_background == 0 or n_labelled == 0:
            # Nothing to balance — fall through to ordinary shuffle
            print(f"Class balancing: all samples are {'labelled' if n_background == 0 else 'background'}, skipping sampler")
        else:
            # Each group gets weight = 1 / group_size, so both groups are drawn
            # equally often on average (each epoch sees ~n_total/2 of each).
            w_labelled   = 1.0 / n_labelled
            w_background = 1.0 / n_background
            sample_weights = np.where(is_labelled, w_labelled, w_background).astype(np.float32)

            # num_samples = n_labelled keeps the epoch the same length as it was
            # without the sampler (i.e. same number of optimizer steps per epoch).
            # Each batch is drawn ~50% bird / ~50% background, but we stop after
            # n_labelled draws — the same count as the pre-background dataset had.
            # Using n_total would give 2-3x more batches per epoch (overfits).
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=n_labelled,
                replacement=True
            )
            shuffle_train = False  # Can't use shuffle with a sampler

            print(f"Class balancing enabled (multi-label aware):")
            print(f"  Labelled samples : {n_labelled} (weight/sample={w_labelled:.5f})")
            print(f"  Background samples: {n_background} (weight/sample={w_background:.5f})")
            print(f"  Draws per epoch  : {n_labelled} (~{n_labelled//2} bird, ~{n_labelled//2} background)")
    
    # Create data loaders
    # Determine collate function based on mode. Context embedding produces a
    # standard full-width sample per item, so it uses the standard collate even
    # when combined with fg/bg decomposition flags.
    if fg_bg_reconstruct and not context_embed:
        if mixup_alpha > 0:
            print(f"WARNING: --fg-bg-swap overrides mixup (mixup disabled); "
                  f"batches are built from 4 bg/fg combinations instead")
        print(f"FG/BG swap collate: batch of {batch_size} = {batch_size // 4} samples x 4 combinations")
        train_collate_fn = FgBgSwapCollate(train_dataset)
        if union_mix_prob > 0:
            print(f"Union-mix enabled: prob={union_mix_prob} (elementwise max, OR'd labels)")
            train_collate_fn = UnionMixCollate(train_collate_fn, prob=union_mix_prob)
        val_collate_fn = None
    elif mixup_alpha > 0:
        # Standard mode with mixup/cutmix
        if mixup_mode == 'mixup':
            print(f"Mixup enabled with alpha={mixup_alpha}")
            train_collate_fn = MixupCollate(mixup_alpha)
        elif mixup_mode == 'cutmix':
            print(f"CutMix enabled with alpha={mixup_alpha}")
            train_collate_fn = CutMixCollate(mixup_alpha)
        elif mixup_mode == 'both':
            print(f"Mixup + CutMix enabled with alpha={mixup_alpha} (50/50 mix)")
            train_collate_fn = MixupCutMixCollate(mixup_alpha, mixup_prob=0.5)
        else:
            raise ValueError(f"Invalid mixup_mode: {mixup_mode}. Must be 'mixup', 'cutmix', or 'both'")
        val_collate_fn = None
    else:
        # Standard mode without mixup
        train_collate_fn = None
        val_collate_fn = None
    
    if fg_bg_reconstruct and not context_embed:
        # The collate combines batch_size/4 quarter-samples into a full batch, so
        # the loader must draw batch_size/4 raw items per batch to end up with
        # batch_size combined samples.
        train_batch_size = max(1, batch_size // 4)
    else:
        train_batch_size = batch_size

    train_loader = TorchDataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=shuffle_train,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=train_collate_fn
    )
    
    # Only create validation loader if validation dataset exists
    if val_dataset is not None:
        val_loader = TorchDataLoader(
            val_dataset, 
            batch_size=batch_size, 
            shuffle=False, 
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=val_collate_fn
        )
    else:
        val_loader = None
    
    return train_loader, val_loader


class FgBgSwapCollate:
    """Collate that expands batch_size/4 quarter-samples into a full batch via the
    4 background/foreground cross-combinations of each sample with a random partner.

    Each dataset item (fg_bg_reconstruct=True, training) is ([4 raw 2D variants],
    idx, partner_idx), with variants in generate_spectrogram_combinations order:
        variant 0: bg A + fg A   (A = this sample)      -> label of A
        variant 1: bg A + fg B   (B = random partner)   -> label of B
        variant 2: bg B + fg A                           -> label of A
        variant 3: bg B + fg B                           -> label of B
    LABELS FOLLOW THE FOREGROUND: variants 0/2 carry this sample's label,
    variants 1/3 carry the partner's label.
    """

    def __init__(self, dataset):
        self.dataset = dataset

    def __call__(self, batch):
        xs, ys = [], []
        for variants, idx, partner_idx in batch:
            for raw in variants:
                x, _shift = self.dataset._process_loaded_raw(np.asarray(raw, dtype=np.float32))
                xs.append(x)
            own = self.dataset.labels[idx]
            partner = self.dataset.labels[partner_idx]
            # variants 0 and 2 use this sample's label; 1 and 3 use the partner's.
            ys.extend([own, partner, own, partner])
        return torch.stack(xs), torch.stack(ys)


class UnionMixCollate:
    """Wraps FgBgSwapCollate: with probability `prob`, merges pairs of samples by
    elementwise MAX of their (log) spectrograms, with labels = union (logical OR).

    Rationale: overlapping bird calls occupy mostly disjoint time-frequency bins,
    so the louder source dominates each bin. Elementwise max of log-spectrograms
    approximates this far better than mixup's convex blend (which produces a
    ghostly average and fractional labels). The OR'd label teaches the model that
    BOTH species are present, matching the polyphonic field recordings.

    Only pairs where both samples carry at least one label are merged, so pure
    background samples are never turned into phantom birds.
    """

    def __init__(self, base_collate, prob=0.5):
        self.base_collate = base_collate
        self.prob = prob

    def __call__(self, batch):
        data, labels = self.base_collate(batch)
        if self.prob <= 0:
            return data, labels

        n = data.size(0)
        has_label = labels.sum(dim=1) > 0
        perm = torch.randperm(n)
        # Pair i with perm[i]; merge only when both have a label and coin flip passes.
        merge = has_label & has_label[perm] & (torch.rand(n) < self.prob)
        # Avoid double-merging a pair (i merged into j and j into i): only merge
        # when i < perm[i] so each unordered pair is considered once.
        merge = merge & (torch.arange(n) < perm)

        mixed_data = data.clone()
        mixed_labels = labels.clone()
        for i in torch.nonzero(merge).flatten().tolist():
            j = int(perm[i])
            mixed_data[i] = torch.maximum(data[i], data[j])
            mixed_labels[i] = torch.clamp(labels[i] + labels[j], max=1.0)
        return mixed_data, mixed_labels


class MixupCollate:
    """Collate function that applies mixup augmentation to batches.
    
    Mixup is applied at SPECTROGRAM level (linear domain before log transform),
    which is computationally efficient and preserves spectrogram structure.
    This is much cheaper than audio-level mixing which requires regenerating spectrograms.
    """
    
    def __init__(self, alpha=0.3):
        """
        Args:
            alpha: Mixup interpolation strength (beta distribution parameter)
                   Recommended: 0.2-0.3 for spectrograms (lower than audio-level)
        """
        self.alpha = alpha
    
    def __call__(self, batch):
        """Apply mixup to a batch of samples.
        
        Args:
            batch: List of (data, label) tuples from dataset
            
        Returns:
            Mixed batch (data_tensor, label_tensor)
            
        Note: Spectrograms are already in log domain when they arrive here,
              so we're mixing log-spectrograms. This works well in practice.
        """
        # Default collate
        data = torch.stack([item[0] for item in batch])
        labels = torch.stack([item[1] for item in batch])
        
        if self.alpha > 0:
            # Sample mixing coefficient from Beta distribution
            lam = np.random.beta(self.alpha, self.alpha)
            
            # Random permutation of batch
            batch_size = data.size(0)
            index = torch.randperm(batch_size)
            
            # Identify which samples are all-zero (noise samples)
            # Don't mixup noise samples - they need to stay exactly zero
            zero_mask = (labels.sum(dim=1) == 0)  # Shape: (batch_size,)
            zero_mask_permuted = zero_mask[index]
            
            # Only mix if BOTH samples are non-zero (both have birds)
            can_mix = ~zero_mask & ~zero_mask_permuted  # Shape: (batch_size,)
            
            # Mix inputs and labels only where allowed
            mixed_data = data.clone()
            mixed_labels = labels.clone()
            
            if can_mix.any():
                mixed_data[can_mix] = lam * data[can_mix] + (1 - lam) * data[index][can_mix]
                mixed_labels[can_mix] = lam * labels[can_mix] + (1 - lam) * labels[index][can_mix]
            
            return mixed_data, mixed_labels
        else:
            return data, labels


class CutMixCollate:
    """Collate function that applies CutMix augmentation to batches.
    
    CutMix cuts rectangular regions from one spectrogram and pastes them onto another,
    unlike Mixup which blends entire spectrograms. This preserves local structure better
    and forces models to recognize birds from partial spectrograms.
    
    Reference: CutMix: Regularization Strategy to Train Strong Classifiers with 
               Localizable Features (https://arxiv.org/abs/1905.04899)
    """
    
    def __init__(self, alpha=0.3):
        """
        Args:
            alpha: CutMix interpolation strength (beta distribution parameter)
                   Controls the size of the cut region. Same semantics as Mixup.
        """
        self.alpha = alpha
    
    def __call__(self, batch):
        """Apply CutMix to a batch of samples.
        
        Args:
            batch: List of (data, label) tuples from dataset
            
        Returns:
            Mixed batch (data_tensor, label_tensor)
        """
        # Default collate
        data = torch.stack([item[0] for item in batch])
        labels = torch.stack([item[1] for item in batch])
        
        if self.alpha > 0:
            # Sample mixing coefficient from Beta distribution
            lam = np.random.beta(self.alpha, self.alpha)
            
            # Random permutation of batch
            batch_size = data.size(0)
            index = torch.randperm(batch_size)
            
            # Identify which samples are all-zero (noise samples)
            # Don't cutmix noise samples - they need to stay exactly zero
            zero_mask = (labels.sum(dim=1) == 0)  # Shape: (batch_size,)
            zero_mask_permuted = zero_mask[index]
            
            # Only mix if BOTH samples are non-zero (both have birds)
            can_mix = ~zero_mask & ~zero_mask_permuted  # Shape: (batch_size,)
            
            if can_mix.any():
                # Generate random bounding box
                # Box area should be proportional to (1 - lam) so that lambda represents
                # the proportion of the ORIGINAL image kept
                _, _, H, W = data.shape
                cut_ratio = np.sqrt(1.0 - lam)  # Square root for 2D area
                cut_h = int(H * cut_ratio)
                cut_w = int(W * cut_ratio)
                
                # Random center point for the box
                cx = np.random.randint(W)
                cy = np.random.randint(H)
                
                # Bounding box coordinates (with clipping)
                x1 = np.clip(cx - cut_w // 2, 0, W)
                x2 = np.clip(cx + cut_w // 2, 0, W)
                y1 = np.clip(cy - cut_h // 2, 0, H)
                y2 = np.clip(cy + cut_h // 2, 0, H)
                
                # Actual lambda based on the realized box area
                actual_lam = 1.0 - ((x2 - x1) * (y2 - y1)) / (H * W)
                
                # Apply CutMix: paste cut region from permuted batch onto original
                mixed_data = data.clone()
                mixed_data[can_mix, :, y1:y2, x1:x2] = data[index][can_mix, :, y1:y2, x1:x2]
                
                # Mix labels according to actual area ratio
                mixed_labels = actual_lam * labels.clone()
                mixed_labels[can_mix] = actual_lam * labels[can_mix] + (1.0 - actual_lam) * labels[index][can_mix]
                
                return mixed_data, mixed_labels
            else:
                return data, labels
        else:
            return data, labels


class MixupCutMixCollate:
    """Collate function that randomly applies either Mixup or CutMix.
    
    Combines both augmentation strategies for maximum regularization.
    """
    
    def __init__(self, alpha=0.3, mixup_prob=0.5):
        """
        Args:
            alpha: Interpolation strength for both methods
            mixup_prob: Probability of using mixup (vs cutmix)
        """
        self.alpha = alpha
        self.mixup_prob = mixup_prob
        self.mixup_collate = MixupCollate(alpha)
        self.cutmix_collate = CutMixCollate(alpha)
    
    def __call__(self, batch):
        """Randomly apply either Mixup or CutMix."""
        if np.random.rand() < self.mixup_prob:
            return self.mixup_collate(batch)
        else:
            return self.cutmix_collate(batch)


def get_dataset_info(folder):
    """Get dataset information from labels file."""
    labels_file = os.path.join(folder, "labels.json")
    
    with open(labels_file, 'r') as f:
        data = json.load(f)
    return {
        'num_classes': data['num_classes'],
        'class_names': data['categories']
    }


def extract_signal_regions(spec_linear, log_offset=1e-7, eps=1e-6, thresh_percentile=90.0, min_component_size=20):
    """
    Extract signal regions from a spectrogram (same as shape_extract_sequences.py).
    
    Args:
        spec_linear: Raw linear spectrogram
        log_offset: Offset for log conversion
        eps: Small epsilon for numerical stability
        thresh_percentile: Percentile threshold for energy
        min_component_size: Minimum component size in pixels
    
    Returns:
        spec_normalized: Normalized spectrogram (H, W)
        labeled_regions: Integer array where each connected component has a unique label (H, W)
    """
    spec_linear = spec_linear + log_offset
    min_val = np.min(spec_linear)
    spec_db = np.abs(10 * (np.log10(spec_linear) - np.log10(min_val)))
    
    H, W = spec_db.shape
    sorted_rows = np.sort(spec_db, axis=1)
    background_pixels = sorted_rows[:, : W // 2]
    
    background_mean = np.mean(background_pixels, axis=1, keepdims=True)
    background_var = np.var(background_pixels, axis=1, keepdims=True)
    
    spec_normalized = (spec_db - background_mean) / (np.sqrt(background_var) + eps)
    
    energy_threshold = np.percentile(spec_normalized, thresh_percentile)
    high_energy_mask = spec_normalized > energy_threshold
    
    labels_array, _ = label(high_energy_mask)
    component_sizes = np.bincount(labels_array.ravel())
    
    keep_component = component_sizes >= min_component_size
    keep_component[0] = False
    
    labeled_regions = np.where(keep_component[labels_array], labels_array, 0)
    
    return spec_normalized, labeled_regions
