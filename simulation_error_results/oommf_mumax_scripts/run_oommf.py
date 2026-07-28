import json
import sys

import discretisedfield as df
import mammos_analysis
import mammos_entity as me
import mammos_units as u
import micromagneticdata as md
import micromagneticmodel as mm
import numpy as np
import oommfc as mc
import pandas as pd


def launch_sim(Ms: float, A: float, Ku: float):
    Ms = Ms
    A = A
    Ku = Ku
    k_theta = 0.0
    k_phi = 0.0
    k_vect = np.array(
        [
            np.sin(k_theta) * np.cos(k_phi),
            np.sin(k_theta) * np.sin(k_phi),
            np.cos(k_theta),
        ]
    )
    h_vect = np.array(
        [
            0.0,
            0.01745,
            0.99984,
        ]
    )
    hstart = (1.0 * u.T).to(u.A / u.m, equivalencies=u.magnetic_flux_field()).value
    hfinal = (-10.0 * u.T).to(u.A / u.m, equivalencies=u.magnetic_flux_field()).value
    hstep = (-5 * u.mT).to(u.A / u.m, equivalencies=u.magnetic_flux_field()).value
    hn = int((hfinal - hstart) / hstep)

    system = mm.System(name="hystloop")
    l_cube = 50e-9
    dx = 1e-9
    region = df.Region(p1=(0, 0, 0), p2=(l_cube, l_cube, l_cube))
    mesh = df.Mesh(region=region, cell=(dx, dx, dx))
    system.energy = (
        mm.Exchange(A=A)
        + mm.UniaxialAnisotropy(K=Ku, u=tuple(k_vect))
        + mm.Demag()
        + mm.Zeeman(H=tuple(h_vect))
    )
    system.m = df.Field(mesh, nvdim=3, value=np.array([0, 0, 1]), norm=Ms)

    hd = mc.HysteresisDriver()
    hd.drive(
        system,
        Hsteps=[
            [tuple(hstart * h_vect), tuple(hfinal * h_vect), hn],
        ],
        dirname="outdir",
        n_threads=4,
    )

    # read data
    data = md.Data(name="hystloop", dirname="outdir")
    drive = data[-1]

    m_h = np.dot(Ms * drive.table.data[["mx", "my", "mz"]].to_numpy(), h_vect)
    H_arr = np.dot(
        (
            drive.table.data[
                ["Bx_hysteresis", "By_hysteresis", "Bz_hysteresis"]
            ].to_numpy()
            * u.mT
        )
        .to(u.A / u.m, equivalencies=u.magnetic_flux_field())
        .value,
        h_vect,
    )

    H = me.Entity("ExternalMagneticField", value=H_arr, unit=u.A / u.m)
    M = me.Ms(m_h, unit=u.A / u.m)

    # Save the hysteresis loop data to a file
    hyst_data = pd.DataFrame({"H (A/m)": H_arr, "M (A/m)": m_h})
    hyst_data.to_csv("hystloop.dat", index=False, sep="\t")

    extrinsic_properties = mammos_analysis.hysteresis.extrinsic_properties(
        H,
        M,
        demagnetization_coefficient=1 / 3,
    )

    # Export inputs and outputs to JSON
    parameters = {"Ms": Ms, "A": A, "K1": Ku}
    parameters["Hc"] = extrinsic_properties.Hc.q.to(u.A / u.m).value
    parameters["Mr"] = extrinsic_properties.Mr.q.to(u.A / u.m).value
    parameters["BHmax"] = extrinsic_properties.BHmax.q.to(u.J / u.m**3).value
    with open("parameters.json", "w") as f:
        json.dump(parameters, f, indent=4)


if __name__ == "__main__":
    launch_sim(float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))
