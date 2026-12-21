

def _build_cli_parser() -> argparse.ArgumentParser:
    """Construct the unified CLI parser (``train``, ``evaluate``, ``predict``, ``self-test``, ``gui``, ``gui-tk``)."""
    parser = argparse.ArgumentParser(
        description="Mixed-granularity E(3)-mu GNN training and inference tools."
    )
    subparsers = parser.add_subparsers(dest="command")
    _m2d_add_cli(subparsers)
    _prepare_optics_parser(subparsers)

    train_parser = subparsers.add_parser(
        "train", help="Train from canonical HDF5 or legacy extXYZ"
    )
    train_parser.add_argument("--config", help="JSON TrainConfig file")
    train_parser.add_argument("--dataset")
    train_parser.add_argument("--companion")
    train_parser.add_argument("--subset-fraction", type=float)
    train_parser.add_argument("--warmup-freeze-epochs", type=int)
    train_parser.add_argument("--mixed2d-joint-mass-rows", "--joint-mass-rows", type=int)
    for name in ("include-unsafe-train", "baseline", "prototype-holdout"):
        train_parser.add_argument("--mixed2d-" + name, "--" + name,
                                  action=argparse.BooleanOptionalAction, default=None)
    train_parser.add_argument("--w-static-polarizability-reduced", type=float)
    train_parser.add_argument("--static-data")
    train_parser.add_argument("--response-data")
    train_parser.add_argument("--mode", choices=("base", "response", "joint"))
    train_parser.add_argument("--base-ckpt")
    train_parser.add_argument("--out-ckpt")
    train_parser.add_argument("--device")
    train_parser.add_argument(
        "--cpu-threads", help="PyTorch CPU threads: 'auto' or a positive integer"
    )
    train_parser.add_argument("--dtype", choices=("float32", "float64"))
    train_parser.add_argument("--epochs", type=int)
    train_parser.add_argument("--batch-size", type=int)
    train_parser.add_argument("--lr", type=float)
    train_parser.add_argument("--force-loss", choices=("mse", "huber"))
    train_parser.add_argument("--force-huber-delta", type=float)
    train_parser.add_argument("--stress-loss", choices=("mse", "huber"))
    train_parser.add_argument("--stress-huber-delta", type=float)
    train_parser.add_argument("--energy-huber-delta", type=float, help="Energy Huber threshold in eV/atom. Zero selects MSE.")
    train_parser.add_argument("--dipole-huber-delta", type=float, help="Dipole Huber threshold in e·Å")
    train_parser.add_argument("--polarizability-huber-delta", type=float, help="Polarizability Huber threshold in Å³")
    train_parser.add_argument("--weight-decay", type=float)
    train_parser.add_argument("--ema-decay", type=float, help="EMA decay for evaluation and saved checkpoints; zero disables averaging")
    train_parser.add_argument("--force-residual-scale", type=float)
    train_parser.add_argument("--stress-residual-scale", type=float)
    train_parser.add_argument("--fit-energy-reference-offsets", action=argparse.BooleanOptionalAction, default=None)
    train_parser.add_argument("--balance-force-stress-batches", action=argparse.BooleanOptionalAction, default=None)
    train_parser.add_argument("--val-fraction", type=float)
    train_parser.add_argument("--seed", type=int)
    train_parser.add_argument("--r-max", type=float)
    train_parser.add_argument("--channels", type=int)
    train_parser.add_argument("--interactions", type=int)
    train_parser.add_argument("--radial-basis", type=int)
    train_parser.add_argument("--sheet-stress-huber-delta", type=float,
                              help="2D sheet stress Huber threshold in N/m")
    train_parser.add_argument("--wire-stress-huber-delta", type=float,
                              help="1D wire stress Huber threshold in eV/Å")
    train_parser.add_argument(
        "--auto-pad-2d-vacuum", action=argparse.BooleanOptionalAction, default=None,
        help="Pad zero-vacuum 2D cells along the slab normal before graph construction",
    )
    train_parser.add_argument(
        "--vacuum-padding-angstrom", type=float,
        help="Vacuum thickness in Å added by --auto-pad-2d-vacuum (default 20.0)",
    )
    for name in (
        "energy", "forces", "stress", "stress-sheet", "stress-wire",
        "piezoelectric", "magnetoelastic",
        "dipole", "polarizability", "charges",
        "atomic-dipoles", "atomic-polarizability", "c6", "bec",
        "magnetic-moments", "effective-field", "j", "di", "dmi",
        "bec-sum-rule", "coupling-consistency",
        "ipa", "rpa", "bse", "shg", "alpha-static", "optical-prior",
        "gap-pos", "zero-gap", "optical-onset-consistency",
        "ionic-dielectric", "relaxed-dielectric", "stiffness-sheet",
        "exciton-binding", "binding-energy-areal",
    ):
        train_parser.add_argument(f"--w-{name}", type=float)
    _add_gap_threshold_arguments(train_parser)
    _add_optical_train_arguments(train_parser)
    _add_elastic_train_arguments(train_parser)
    train_parser.add_argument(
        "--training-stage", choices=("base", "response", "joint", "a", "b", "c"),
        help="Socket set for the unified model; A/base, B/response, C/joint",
    )
    _add_desktop_options(train_parser, legacy=False)
    train_parser.add_argument("--enable-all-physics", action="store_true")
    train_parser.add_argument(
        "--no-label-aware-coupling",
        action="store_true",
        help="Accepted for checkpoint and CLI compatibility",
    )
    train_parser.add_argument("--no-epoch-artifacts", action="store_true")
    train_parser.add_argument("--no-epoch-plots", action="store_true", help="Keep checkpoints and metrics without rendering plots")
    train_parser.add_argument("--no-sevennet", action="store_true")
    train_parser.add_argument(
        "--no-stream-hdf5", action="store_true",
        help="Materialize canonical HDF5 in RAM (debug/compatibility only)",
    )
    train_parser.add_argument(
        "--no-graph-cache", action="store_true",
        help="Build neighbors on demand every epoch instead of using a disk cache",
    )
    train_parser.add_argument("--graph-cache-dir")

    evaluate_parser = subparsers.add_parser(
        "evaluate", help="Evaluate a safe checkpoint"
    )
    evaluate_parser.add_argument("checkpoint")
    evaluate_parser.add_argument("dataset")
    evaluate_parser.add_argument(
        "--split", default="test", choices=("train", "val", "test", "all")
    )
    evaluate_parser.add_argument("--batch-size", type=int, default=4)
    evaluate_parser.add_argument("--device", default="auto")
    _add_inference_arguments(evaluate_parser)
    evaluate_parser.add_argument("--output")
    evaluate_parser.add_argument("--companion")
    evaluate_parser.add_argument("--mode", choices=("base", "ground", "joint", "response", "pretrain"))
    evaluate_parser.add_argument("--joint-mass-rows", type=int)
    evaluate_parser.add_argument("--epc-ad-mode", choices=("head", "hybrid", "exact"))
    evaluate_parser.add_argument("--baseline-checkpoint", help="Evaluate a Base mechanical reference on the same selected structures")
    evaluate_parser.add_argument(
        "--match-training-validation", action="store_true",
        help="Recreate the mixed L1/L2 checkpoint's recorded validation sample",
    )

    self_test_parser = subparsers.add_parser(
        "self-test", help="Run deterministic physics checks"
    )
    self_test_parser.add_argument("--data-pipeline", action="store_true",
                                  help="Also run data, train/evaluate and checkpoint integration regressions")
    self_test_parser.add_argument("--quick", action="store_true",
                                  help="Run only the fast built-in core physics invariants (~2s)")
    self_test_parser.add_argument("--seed", type=int, default=7)
    self_test_parser.add_argument("--output")
    subparsers.add_parser("gui", help="Launch the PyQt6 research GUI")
    subparsers.add_parser(
        "gui-tk", help="Launch the Tkinter-compatible interface with the same socket panel"
    )
    return parser


def _cli_train(args: argparse.Namespace) -> Dict[str, Any]:
    """Execute the ``train`` CLI subcommand from JSON config and/or explicit CLI overrides."""
    payload: Dict[str, Any] = {}
    if args.config:
        raw_payload = json.loads(
            Path(args.config).expanduser().read_text(encoding="utf-8")
        )
        payload = _extract_train_config_payload(raw_payload)
    payload.setdefault("mode", "joint")
    supplied = {k:v for k,v in vars(args).items() if v is not None}
    payload.update({k:v for k,v in supplied.items() if k in TrainConfig.__dataclass_fields__})
    aliases = {"channels":"num_channels", "interactions":"num_interactions", "radial_basis":"num_radial_basis"}
    model_payload = dict(payload.get("model", {}))
    for key, value in supplied.items():
        dest = aliases.get(key, key)
        if dest in ModelConfig.__dataclass_fields__:
            model_payload[dest] = value
    if "orbital_basis" in supplied:
        model_payload.pop("orbital_basis_spec", None)
    if args.enable_all_physics:
        model_payload.update(dict.fromkeys(_CLI_BACKBONE_SWITCHES, True))
    payload["model"] = model_payload
    if args.no_label_aware_coupling:
        payload["label_aware_coupling"] = False
    if args.no_epoch_artifacts:
        payload["save_epoch_artifacts"] = False
    if getattr(args, "no_epoch_plots", False):
        payload["save_epoch_plots"] = False
    if args.no_sevennet:
        payload["export_sevennet"] = False
    if args.no_stream_hdf5:
        payload["stream_hdf5"] = False
    if args.no_graph_cache:
        payload["cache_neighbor_graphs"] = False
    config = train_config_from_dict(payload)
    # Mixed L1/L2 HDF5 archives are dispatched to the unified
    # Mixed2DGraphDataset adapter inside train_dual_layer.
    with _temporary_default_dtype(torch.get_default_dtype()):
        checkpoint, validation_score = train_dual_layer(config, print)
    return {
        "checkpoint": checkpoint,
        "validation_score": validation_score,
        "config": _checkpoint_safe(asdict(config)),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI and desktop GUI entry point for ``E3_miu_GNN.py``.

    Launches the PyQt6/Tkinter interface when invoked with no arguments, or
    dispatches ``train``, ``train-2d``, ``evaluate``, ``evaluate-2d``, ``predict``,
    ``prepare-optics``, ``self-test`` (``--quick`` / ``--data-pipeline``), ``gui``,
    and ``gui-tk``.
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] in (["--self-test"], ["--run-tests"]):
        if arguments[0] == "--run-tests" and "--data-pipeline" not in arguments:
            arguments.append("--data-pipeline")
        arguments[0] = "self-test"
    if arguments and (
        arguments[0].startswith("dataset-")
        or arguments[0].startswith("vasp-")
    ):
        # Preserve old command lines without importing offline tooling during
        # normal GUI, training, evaluation, or library use.
        preparation = _load_dataset_preparation_module()
        return preparation.main(arguments)
    if not arguments:
        if HAS_PYQT6:
            return run_qt_gui(sys.modules[__name__])
        if not HAS_TKINTER:
            print(
                "No GUI toolkit is available. Install PyQt6 or Tkinter, or use "
                "the headless 'e3mu' and E3_miu_GNN.py CLI commands.",
                file=sys.stderr,
            )
            return 2
        print(
            "PyQt6 is unavailable; launching the synchronized Tkinter-compatible "
            "interface (same 11 sockets, same e3mu-gui-config-v6 file). "
            "Install PyQt6>=6.7,<7 for the PyQt6 interface.",
            file=sys.stderr,
        )
        App().mainloop()
        return 0
    parser = _build_cli_parser()
    args = parser.parse_args(arguments)
    if args.command == "gui":
        if not HAS_PYQT6:
            parser.error(
                "PyQt6 is required for 'gui'; use 'gui-tk' for the legacy interface"
            )
        return run_qt_gui(sys.modules[__name__])
    if args.command == "gui-tk":
        if not HAS_TKINTER:
            parser.error("Tkinter is required for 'gui-tk'")
        App().mainloop()
        return 0
    if args.command == "train":
        result: Any = _cli_train(args)
    elif args.command == "train-2d":
        result = train_mixed_2d(args)
    elif args.command == "evaluate-2d":
        result = evaluate_mixed_2d(args)
    elif args.command=="prepare-optics":
        result=_prepare_optical_inputs(vars(args))
    elif args.command in {"predict", "predict-2d"}:
        predict = predict_mixed_2d if args.command == "predict-2d" else predict_structures
        result = predict(args)
    elif args.command == "evaluate":
        result = evaluate_checkpoint(
            args.checkpoint, args.dataset, split=args.split,
            batch_size=args.batch_size, device_name=args.device,
            inference_dtype=args.inference_dtype, cpu_threads=args.cpu_threads,
            output_json=args.output, match_training_validation=args.match_training_validation,
            baseline_checkpoint=args.baseline_checkpoint, mode=args.mode,
            joint_mass_rows=args.joint_mass_rows, companion=args.companion, epc_ad_mode=args.epc_ad_mode,
        )
    elif args.command == "self-test":
        try:
            result = run_physics_self_tests(seed=args.seed, output_json=None if args.data_pipeline else args.output, extended=not getattr(args, "quick", False))
        except FileNotFoundError as error:
            if "test_e3_miu_gnn.py" not in str(error):
                raise
            parser.error(str(error))
        if args.data_pipeline:
            suite = _load_regression_suite()
            if suite is None or not hasattr(suite, "_pipeline_regression_checks"):
                parser.error("Pipeline regression checks require tests/test_kernel_regression.py")
            result["data_pipeline"] = suite._pipeline_regression_checks()
            if args.output:
                output = Path(args.output).expanduser()
                output.parent.mkdir(parents=True, exist_ok=True)
                output.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    else:
        parser.print_help()
        return 2
    print(json.dumps(_checkpoint_safe(result), indent=2, sort_keys=True))
    if args.command == "self-test" and not bool(result["all_passed"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
