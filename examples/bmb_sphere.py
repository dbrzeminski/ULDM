"""Compare BMB source-field moments at one exterior point."""
from nbody_uldm.bmb import sphere_moments

for source in ({"boundary": "dirichlet"}, {"boundary": "finite", "U": 0.7}):
    result = sphere_moments(1.0, 1.15, **source, nk=128, L_max=5)
    print(source, result.at_mu(0.37))
    print("Radial gradient multipoles:", result.gradient["r"])
