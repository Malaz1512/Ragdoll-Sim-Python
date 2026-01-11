import time
import math
import pybullet as p
import pybullet_data

# ----------------------------
# Settings you can tweak
# ----------------------------
DT = 1.0 / 240.0
GRAVITY = -9.81

# "Ligaments" (soft joint limit stiffness) and damping
LIMIT_K = 35.0            # stiffness pushing back into joint range
LIMIT_D = 1.2             # damping near limits to prevent jitter
BASE_DAMP = 0.15          # general joint damping (viscous)

# Light "muscle tone" to keep posture somewhat human-like (set 0.0 for pure ragdoll)
TONE_K = 2.5              # pulls joints toward their initial/rest angles
TONE_D = 0.25             # damping for tone controller

MAX_TORQUE = 120.0        # clamp torques for stability
LIMIT_MARGIN_DEG = 3.0    # start pushing back this many degrees before hard limit

REALTIME = True

# ----------------------------
# Helper
# ----------------------------
def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x

# ----------------------------
# Init PyBullet
# ----------------------------
p.connect(p.GUI)
p.setAdditionalSearchPath(pybullet_data.getDataPath())
p.resetSimulation()

p.setGravity(0, 0, GRAVITY)
p.setTimeStep(DT)
p.setPhysicsEngineParameter(
    numSolverIterations=250,
    numSubSteps=2,
    solverResidualThreshold=1e-7
)

# Make it cleaner visually
p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)
p.configureDebugVisualizer(p.COV_ENABLE_SHADOWS, 1)
p.configureDebugVisualizer(p.COV_ENABLE_SEGMENTATION_MARK_PREVIEW, 0)
p.configureDebugVisualizer(p.COV_ENABLE_DEPTH_BUFFER_PREVIEW, 0)
p.configureDebugVisualizer(p.COV_ENABLE_RGB_BUFFER_PREVIEW, 0)

# Ground
plane = p.loadURDF("plane.urdf")
p.changeDynamics(plane, -1, lateralFriction=1.0, restitution=0.0)

# Camera
p.resetDebugVisualizerCamera(
    cameraDistance=3.2,
    cameraYaw=35,
    cameraPitch=-20,
    cameraTargetPosition=[0, 0, 1.0]
)

# ----------------------------
# Load humanoid (rigid links + joints)
# ----------------------------
start_pos = [0, 0, 1.6]
start_orn = p.getQuaternionFromEuler([0, 0, 0])

flags = (p.URDF_USE_SELF_COLLISION |
         p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT |
         p.URDF_MAINTAIN_LINK_ORDER)

humanoid = p.loadURDF("humanoid/humanoid.urdf", start_pos, start_orn, flags=flags)

# Dynamics tuning on all links (helps "realistic settling")
num_joints = p.getNumJoints(humanoid)
for link in range(-1, num_joints):
    p.changeDynamics(
        humanoid, link,
        lateralFriction=1.0,
        spinningFriction=0.02,
        rollingFriction=0.02,
        restitution=0.0,
        linearDamping=0.02,
        angularDamping=0.02
    )

# ----------------------------
# Build joint control list + "rest pose"
# ----------------------------
controlled = []
rest_q = {}
limits = {}

margin = math.radians(LIMIT_MARGIN_DEG)

for j in range(num_joints):
    info = p.getJointInfo(humanoid, j)
    joint_type = info[2]
    lo = float(info[8])
    hi = float(info[9])

    # Only control 1-DOF joints we can torque directly
    if joint_type == p.JOINT_REVOLUTE:
        # Disable any built-in motors
        p.setJointMotorControl2(humanoid, j, p.VELOCITY_CONTROL, targetVelocity=0, force=0)

        # Rest angle = initial angle at spawn
        q0 = p.getJointState(humanoid, j)[0]
        rest_q[j] = q0

        # Use URDF limits if valid; otherwise treat as "continuous"
        if lo < hi:
            limits[j] = (lo, hi)
        else:
            limits[j] = None

        controlled.append(j)

    elif joint_type == p.JOINT_PRISMATIC:
        # (Humanoid URDF typically won’t have these, but handle anyway)
        p.setJointMotorControl2(humanoid, j, p.VELOCITY_CONTROL, targetVelocity=0, force=0)
        q0 = p.getJointState(humanoid, j)[0]
        rest_q[j] = q0
        if lo < hi:
            limits[j] = (lo, hi)
        else:
            limits[j] = None
        controlled.append(j)

# ----------------------------
# Soft-limit + damping + tone controller (makes joints "human-like")
# ----------------------------
def compute_joint_torque(j, q, dq):
    tau = 0.0

    # baseline viscous joint damping (like tissues)
    tau += -BASE_DAMP * dq

    # soft joint limits (ligaments)
    lim = limits[j]
    if lim is not None:
        lo, hi = lim
        # start resisting slightly before the hard limit (prevents snapping)
        lo_eff = lo + margin
        hi_eff = hi - margin

        if q < lo_eff:
            # push up toward lo_eff
            tau += LIMIT_K * (lo_eff - q) - LIMIT_D * dq
        elif q > hi_eff:
            # push down toward hi_eff
            tau += -LIMIT_K * (q - hi_eff) - LIMIT_D * dq

    # light muscle tone toward rest pose (optional but looks more human)
    if TONE_K > 0.0:
        q0 = rest_q[j]
        tau += TONE_K * (q0 - q) - TONE_D * dq

    # clamp
    tau = clamp(tau, -MAX_TORQUE, MAX_TORQUE)
    return tau

# ----------------------------
# Sim loop
# ----------------------------
paused = False
print("Controls: [SPACE]=pause/resume, [R]=reset pose, [Q]=quit")

while p.isConnected():
    keys = p.getKeyboardEvents()

    if ord(' ') in keys and keys[ord(' ')] & p.KEY_WAS_TRIGGERED:
        paused = not paused

    if ord('q') in keys and keys[ord('q')] & p.KEY_WAS_TRIGGERED:
        break

    if ord('r') in keys and keys[ord('r')] & p.KEY_WAS_TRIGGERED:
        # Re-capture current pose as new rest pose
        for j in controlled:
            rest_q[j] = p.getJointState(humanoid, j)[0]

    if not paused:
        # Apply torques to enforce realistic joint behavior
        for j in controlled:
            q, dq = p.getJointState(humanoid, j)[0:2]
            tau = compute_joint_torque(j, q, dq)
            p.setJointMotorControl2(humanoid, j, controlMode=p.TORQUE_CONTROL, force=tau)

        p.stepSimulation()

    if REALTIME:
        time.sleep(DT)
