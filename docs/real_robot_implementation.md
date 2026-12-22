# Physical UR10 implementation

The physical system combines an eye-in-hand Azure Kinect DK, measured UR10 joints, ROS1 interfaces, PyKDL kinematics, bounded trajectories and Robotiq contact/grasp sequencing. It is a substantive implementation and experimental component.

Finite camera targets map through mounting transforms into IK; differential corrections map into bounded joint increments. Feedback freshness, association, settling and trajectory completion qualify policy advancement. Application checks do not replace commissioned robot safety infrastructure. The authored URDF/PyKDL adapter is retained; institute models and installed driver/controller/launch sources are not.

## Sensing adaptations

Blue-object shadow/background contamination motivated validation and same-capture alternative-region recovery. Green/red measured filtered-top coverage was 52.08% versus 9.80% in the documented comparison; these denominators differ from displayed RGB contours. The red variant infers a top plane using measured table support and known 40 mm height. Inferred geometry is not measured object depth. It requires observable planar support and geometric consistency.

## Positioning to grasp

Physical precision uses 5 px centroid, 5% relative raster-area and 5° symmetry-aware orientation error, plus validity checks. It does not require simulation's five-observation native convergence. Accepted positioning precedes fresh surface geometry, near-vertical fixed-orientation descent, closure/contact checks and reverse-path lift. The contact segment has no continuously correcting visual feedback.

Selected records cover blue 80×80×40 mm, green 120×50×40 mm and red 150×50×40 mm objects, three executions each. Mean terminal errors are 3.84 px, 4.07% and 0.73°. Operator/video confirmation remains separate from machine classifications. Joint logs do not independently measure metric object lift. Historical blue records do not establish every later software bound. HEAD source is not proof that all nine runs used byte-identical software; archived run-specific snapshots take precedence for historical details.

Hardware reproduction requires authorised models/equipment, valid calibration, SDKs, drivers/controllers, operator authority and independent commissioning. Offline release tools do not construct hardware interfaces.
