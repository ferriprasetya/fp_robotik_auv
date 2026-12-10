std_msgs/Header header

# Defect class: "crack", "corrosion", "biofouling", or "none"
string defect_type

# Detection confidence in [0.0, 1.0]
float32 confidence

# Estimated 3D world position of the detected defect
geometry_msgs/Point position

# Measured standoff distance to surface (meters)
float32 standoff_distance

