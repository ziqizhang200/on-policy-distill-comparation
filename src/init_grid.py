"""Validation helpers for fixed-cohort initialization/distillation experiments."""
import math

BRANCHES = ('continued_sft', 'forward_kl', 'reverse_kl', 'js', 'sampled_reverse_kl')
INITIALIZATIONS = ('32', '64', '128', '256')


def validate_fixed_cohort(train_ids, eval_ids, train_split, validation_split, excluded_train, excluded_validation):
    if len(train_ids) != 256 or len(set(train_ids)) != 256:
        raise ValueError('Training cohort must contain 256 distinct IDs')
    if len(eval_ids) != 128 or len(set(eval_ids)) != 128:
        raise ValueError('Validation cohort must contain 128 distinct IDs')
    if not set(train_ids).issubset(train_split) or not set(eval_ids).issubset(validation_split):
        raise ValueError('Cohort IDs do not belong to their splits')
    if set(train_ids) & set(excluded_train) or set(eval_ids) & set(excluded_validation):
        raise ValueError('Cohort overlaps prior training or validation')
    if set(train_ids) & set(eval_ids):
        raise ValueError('Training and validation cohorts overlap')


def validate_grid_config(config):
    for key in ('max_length', 'max_prompt_tokens', 'rollout_max_new_tokens', 'max_new_tokens'):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f'{key} must be a positive integer')
    if config['max_new_tokens'] != 256 or config.get('trial_seed') != 42:
        raise ValueError('Grid requires seed 42 and greedy evaluation limit 256')
    if config.get('max_steps') != 256 or config['max_prompt_tokens'] != 384:
        raise ValueError('Grid requires 256 steps and prompt limit 384')
    if config.get('quantization') != 'nf4':
        raise ValueError('Grid requires NF4')
    if config.get('match_supervised_tokens', False) is not False:
        raise ValueError('Grid requires all supervised response positions')
    lr = config['learning_rate']
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
        raise ValueError('Invalid learning rate')
