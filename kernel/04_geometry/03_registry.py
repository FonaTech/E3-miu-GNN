

@dataclass(frozen=True)
class ControlSpec:
    """Declarative description of one socket control for the unified GUI."""

    key: str
    label: str
    kind: str                     # "float" | "int" | "bool" | "choice"
    default: Any
    minimum: Optional[float] = None
    maximum: Optional[float] = None
    choices: Tuple[Any, ...] = ()
    help: str = ""

    @property
    def config_key(self):
        # Keep a single live widget for the two names of the V16 weight.
        return "strain_tangent_weight" if self.key == "w_elastic_consistency" else self.key

    def to_dict(self) -> Dict[str, Any]:
        return {**({"config_key": self.config_key} if self.key != self.config_key else {}), "key": self.key, "label": self.label, "kind": self.kind,
                "default": self.default, "minimum": self.minimum,
                "maximum": self.maximum, "choices": list(self.choices),
                "help": self.help}


@dataclass(frozen=True)
class SocketUISpec:
    """Everything the graphical shell needs to render one socket panel."""

    socket_id: str
    title: str
    summary: str
    group: str = "physics"
    stages: Tuple[str, ...] = ("base", "response", "joint")
    domains: Tuple[int, ...] = (0, 1, 2, 3)
    targets: Tuple[str, ...] = ()
    controls: Tuple[ControlSpec, ...] = ()
    default_weight: float = 1.0
    requires: Tuple[str, ...] = ()
    # (manifest label, TrainConfig weight field) pairs. The router multiplies
    # each field by the socket weight and zeroes it when the socket is off or
    # the label is absent, so a new socket needs no GUI code for its losses.
    loss_fields: Tuple[Tuple[str, str], ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        return {"socket_id": self.socket_id, "title": self.title,
                "summary": self.summary, "group": self.group,
                "stages": list(self.stages), "domains": list(self.domains),
                "targets": list(self.targets),
                "controls": [control.to_dict() for control in self.controls],
                "default_weight": float(self.default_weight),
                "requires": list(self.requires),
                "loss_fields": [list(pair) for pair in self.loss_fields]}


@dataclass
class SocketState:
    """Resolved activation state of one socket for one dataset manifest."""

    socket_id: str
    state: str
    enabled: bool
    weight: float = 1.0
    reason: str = ""

    @property
    def active(self) -> bool:
        return self.state == SOCKET_ACTIVE and self.enabled

    def to_dict(self) -> Dict[str, Any]:
        return {"socket_id": self.socket_id, "state": self.state,
                "enabled": bool(self.enabled), "weight": float(self.weight),
                "reason": self.reason}


@dataclass
class SocketContext:
    """Shared per-forward inputs that more than one socket may read."""

    cfg: Any
    field: torch.Tensor
    total_charge: torch.Tensor
    enabled: frozenset = frozenset()
    cache: Dict[str, Any] = field(default_factory=dict)


class PhysicsSocket(torch.nn.Module):
    """Base class for one physical contribution with a UI contract.

    ``reserved`` sockets publish a stable UI and output schema before a
    trained head exists; they never activate automatically.
    """

    socket_id: str = "socket"
    reserved: bool = False

    def __init__(self, ui: SocketUISpec):
        super().__init__()
        self.ui = ui

    def available(self) -> bool:
        return True

    def backend_available(self) -> bool:
        """Whether the optional backend can be installed in a new model.

        ``available()`` answers for this model instance, where a socket may
        be unbuilt because its ``enable_*`` flag is off. The GUI router asks
        this question instead, before any model exists.
        """
        return True

    def energy(self, state: BackboneState, batch: Any,
               context: SocketContext) -> Dict[str, torch.Tensor]:
        raise NotImplementedError

    def forward_socket(self,state,batch,context):
        return self.energy(state,batch,context)

    def describe(self) -> Dict[str, Any]:
        return {"socket_id": self.socket_id, "available": bool(self.available()),
                "ui": self.ui.to_dict()}


@functools.lru_cache(maxsize=256)
def _socket_order(spec, stage, names, supplied):
    """Sort an active subgraph before evaluating a single operator."""
    graph = {k:(depth,needs) for k,depth,needs in spec}
    if stage not in (0,1,2,3):
        raise ValueError("Socket stage must lie in 0..3")
    ordered,visited,visiting = [],set(),set()
    def visit(k):
        if k in visited:
            return
        if k in visiting:
            raise ValueError(f"Cyclic physical dependency at {k}")
        if k not in graph:
            raise ValueError(f"Unknown physical operator {k}")
        number,parents = graph[k]
        if number != stage:
            raise ValueError(f"{k} belongs to stage {number}, not {stage}")
        visiting.add(k)
        for p in parents:
            if p not in graph or graph[p][0]>stage:
                raise ValueError(f"Invalid dependency {k} <- {p}")
            if p in names:
                visit(p)
            elif p not in supplied:
                raise ValueError(f"Missing dependency {p} for {k}")
        # Spin and polar response may run independently of charge, and
        # optical readouts can run without bands. When both exist consume
        # this call's freshly computed values in a fixed order.
        for p in _SOCKET_AFTER.get(k,()):
            if p in names:
                visit(p)
        visiting.remove(k)
        visited.add(k)
        ordered.append(k)
    for name in names:
        visit(name)
    return tuple(ordered)


_SOCKET_AFTER = {"polarization_deq":("electrostatics_qeq",),
                 "d4_dispersion":("polarization_deq",),
                 "static_em":("band_hamiltonian",)}
_SOCKET_STAGE = {"pes_core":1,"electrostatics_qeq":1,"spin_hamiltonian":1,
                 "polarization_deq":1,"d4_dispersion":1,"epc_socket":3}


@dataclass(frozen=True)
class _SocketPlan:
    """Pure metadata. No parameter, device, result or live tape is retained."""
    spec: tuple

    def run(self, stage, operations, ready=(), cache=None):
        out = {}
        for name in _socket_order(self.spec,stage,tuple(operations),tuple(ready)):
            out[name] = operations[name]()
            if cache is not None:
                cache[name] = out[name]
        return out

    def energy_feedback(self, charge, spin):
        r = self.run(1,{"electrostatics_qeq":charge,"spin_hamiltonian":spin},("pes_core",))
        return r["electrostatics_qeq"],r["spin_hamiltonian"]

    def response_energy(self, polarization, dispersion):
        r = self.run(1,{"d4_dispersion":dispersion,"polarization_deq":polarization},
                     ("pes_core","electrostatics_qeq"))
        return r["polarization_deq"],r["d4_dispersion"]


def _hamiltonian_energy(pes,local,coulomb,dispersion,spin,response):
    """Exactly one energy ledger for forces and all parameter adjoints."""
    return pes+local+coulomb+dispersion+spin+response


def _permanent_field_energy(permanent,field,activity,induced,xp,charge_work=None):
    work = -_bsum(permanent*field,-1,xp)*activity
    if charge_work is not None:
        work = work-_bsum(charge_work*field,-1,xp)
    return work+induced


def _induced_energy(atomic,alpha,field,batch_index,activity,factor,xp):
    at = field[batch_index]
    moment = factor*xp.einsum("nij,nj->ni",atomic,at)*activity[batch_index][:,None]
    energy = -.5*factor*xp.einsum("bi,bij,bj->b",field,alpha,field)*activity
    z = xp.zeros_like(energy)
    return dict(induced_dipoles=moment,energy=energy,residual=z,iterations=z,stability_shift=z)


class SocketRegistry:
    """Ordered socket collection with manifest resolution and lazy execution."""

    def __init__(self, sockets: Iterable[PhysicsSocket] = ()):
        self._sockets: Dict[str, PhysicsSocket] = {}
        self._default_weights: Dict[str, float] = {}
        for socket in sockets:
            self.register(socket)

    def register(self, socket: PhysicsSocket) -> PhysicsSocket:
        if socket.socket_id in self._sockets:
            raise ValueError(f"duplicate socket id {socket.socket_id!r}")
        self._sockets[socket.socket_id] = socket
        self._plan = None
        self._default_weights[socket.socket_id] = float(socket.ui.default_weight)
        return socket

    def __contains__(self, socket_id: str) -> bool:
        return socket_id in self._sockets

    def get(self, socket_id: str) -> PhysicsSocket:
        return self._sockets[socket_id]

    def ids(self) -> Tuple[str, ...]:
        return tuple(self._sockets)

    def ui_specs(self) -> Tuple[SocketUISpec, ...]:
        return tuple(socket.ui for socket in self._sockets.values())

    def plan(self):
        """Freeze interface metadata for native MLX dispatch and Torch eager execution."""
        plan = getattr(self,"_plan",None)
        if plan is None:
            spec = [(k,int(getattr(s,"stage",_SOCKET_STAGE.get(k,2))),tuple(s.ui.requires))
                    for k,s in self._sockets.items()]
            # Induced moments share the static response interface. They
            # have a distinct energetic dependency, no second UI or weights.
            if "polarization_deq" not in self._sockets:
                spec.append(("polarization_deq",1,("pes_core",)))
            plan = self._plan = _SocketPlan(tuple(spec))
        return plan

    def execute_stage(self,stage,state,batch,context,*,operations=None,ready=()):
        """Execute exactly once per selected channel in this stage.

        Fused implementations bind operations to the actual forward view.
        This matters for FP64 Hessians, functional transforms and frozen
        parameter copies: wrappers must never retain a stale weight view.
        """
        if operations is None:
            active = context.enabled or self.ids()
            operations = {}
            for k,socket in self._sockets.items():
                number = int(getattr(socket,"stage",_SOCKET_STAGE.get(k,2)))
                if (number==stage and k in active and socket.available() and not socket.reserved):
                    operations[k] = functools.partial(socket.forward_socket,state,batch,context)
            ready = tuple(context.cache.get("_executed",()))
        values = self.plan().run(stage,operations,ready,context.cache)
        context.cache.setdefault("_executed",set()).update(values)
        return values


    def resolve_states(self, manifest: Any = None,
                       enabled: Optional[Iterable[str]] = None) -> List[SocketState]:
        """Map each socket to AUTO_ACTIVE, OPTIONAL_COMPAT, or UNAVAILABLE.

        A socket is active when the dataset declares one of its domains and
        the backend module is present. Declared domains that match nothing
        remain optional, so a mixed archive still exposes every panel.
        """
        domains = set()
        if manifest is not None:
            domains = set(int(value) for value in getattr(manifest, "domains", ()))
        chosen = None if enabled is None else set(enabled)
        states: List[SocketState] = []
        for socket in self._sockets.values():
            spec = socket.ui
            if not socket.available():
                states.append(SocketState(socket.socket_id, SOCKET_UNAVAILABLE, False,
                                          self._default_weights[socket.socket_id],
                                          "backend module missing"))
                continue
            if getattr(socket, "reserved", False):
                states.append(SocketState(socket.socket_id, SOCKET_OPTIONAL, False,
                                          self._default_weights[socket.socket_id],
                                          "reserved interface"))
                continue
            if chosen is not None and socket.socket_id not in chosen:
                states.append(SocketState(socket.socket_id, SOCKET_OPTIONAL, False,
                                          self._default_weights[socket.socket_id],
                                          "disabled by configuration"))
                continue
            matched = not domains or bool(domains & set(spec.domains))
            missing = [name for name in spec.requires
                       if name not in self._sockets]
            if matched and not missing:
                states.append(SocketState(socket.socket_id, SOCKET_ACTIVE, True,
                                          self._default_weights[socket.socket_id], "domain match"))
            else:
                reason = ("inactive for this lattice rank" if not matched
                          else "requires " + ", ".join(missing))
                states.append(SocketState(socket.socket_id, SOCKET_OPTIONAL, False,
                                          self._default_weights[socket.socket_id], reason))
        return states

    def energy(self, state: BackboneState, batch: Any, context: SocketContext,
               active: Optional[Iterable[str]] = None) -> Dict[str, Dict[str, torch.Tensor]]:
        """Evaluate only the requested sockets; inactive ones cost nothing."""
        requested = set(self._sockets) if active is None else set(active)
        outputs: Dict[str, Dict[str, torch.Tensor]] = {}
        for socket_id, socket in self._sockets.items():
            if socket_id not in requested or not socket.available():
                continue
            outputs[socket_id] = socket.energy(state, batch, context)
        return outputs
