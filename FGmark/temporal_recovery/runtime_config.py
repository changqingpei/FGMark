import argparse

from .config.parser import json_to_args


DEFAULT_SHARED_CONFIG = {
    'cfg': './config/eval/spring-M.json',
    'path': './models/Tartan-C-T-TSKH-spring540x960-M.pth',
    'url': None,
    'device': 'cuda',
    'input_video': './videoset/i2v_output.mp4',
    'output_dir': None,
    'max_frames': None,
}

SHARED_ARG_KEYS = tuple(DEFAULT_SHARED_CONFIG.keys())


def normalize_optional_value(value):
    if isinstance(value, str):
        value = value.strip()
        if value == '':
            return None
    return value


def namespace_to_overrides(namespace, keys):
    overrides = {}
    for key in keys:
        if hasattr(namespace, key):
            overrides[key] = normalize_optional_value(getattr(namespace, key))
    return overrides


def add_shared_runtime_arguments(parser):
    parser.add_argument(
        '--cfg',
        help='experiment config file; defaults to the shared runtime config when omitted',
        default=argparse.SUPPRESS,
        type=str,
    )
    parser.add_argument(
        '--path',
        help='checkpoint path; leave unset when using --url',
        default=argparse.SUPPRESS,
        type=str,
    )
    parser.add_argument(
        '--url',
        help='checkpoint url; overrides the default local checkpoint when --path is omitted',
        default=argparse.SUPPRESS,
        type=str,
    )
    parser.add_argument(
        '--device',
        help='inference device; defaults to the shared runtime config when omitted',
        default=argparse.SUPPRESS,
        type=str,
    )
    parser.add_argument(
        '--input_video',
        help='path to input video; defaults to the shared runtime config when omitted',
        default=argparse.SUPPRESS,
        type=str,
    )
    parser.add_argument(
        '--output_dir',
        help='directory for outputs; relative paths are stored under test_output_set/',
        default=argparse.SUPPRESS,
        type=str,
    )
    parser.add_argument(
        '--max_frames',
        help='optionally limit the number of frames loaded from the input video',
        default=argparse.SUPPRESS,
        type=int,
    )


def _apply_overrides(args, overrides):
    for key, value in overrides.items():
        setattr(args, key, value)


def build_runtime_args(task_defaults=None, shared_overrides=None, task_overrides=None):
    explicit_shared = {
        key: normalize_optional_value(value)
        for key, value in (shared_overrides or {}).items()
    }
    explicit_task = {
        key: normalize_optional_value(value)
        for key, value in (task_overrides or {}).items()
    }

    shared = dict(DEFAULT_SHARED_CONFIG)
    shared.update(explicit_shared)

    cfg_path = shared.get('cfg') or DEFAULT_SHARED_CONFIG['cfg']
    args = json_to_args(cfg_path)
    shared['cfg'] = cfg_path

    if explicit_shared.get('url') is not None and 'path' not in explicit_shared:
        shared['path'] = None
    elif shared.get('url') is not None and shared.get('path') == DEFAULT_SHARED_CONFIG['path']:
        shared['path'] = None
    if explicit_shared.get('path') is not None and 'url' not in explicit_shared:
        shared['url'] = None
    if shared.get('path') is None and shared.get('url') is None:
        shared['path'] = DEFAULT_SHARED_CONFIG['path']

    _apply_overrides(args, shared)
    _apply_overrides(args, task_defaults or {})
    _apply_overrides(args, explicit_task)
    return args
