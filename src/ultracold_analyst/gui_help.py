"""Help interface components."""

from __future__ import annotations

from .gui_runtime import FontProperties, QtCore, QtGui, QtWidgets, math_to_image, matplotlib
import hashlib
import html as html_module
import io
import re


G2_HELP_HTML = r"""
<h2>G2Processor</h2>
<p>Calculates raw same-shot pair counts <i>G</i><sup>(2)</sup> and a mixed-shot
normalized <i>g</i><sup>(2)</sup> from reconstructed event files.</p>
<h3>Coordinates and selections</h3>
<p>The shared analysis angle rotates reconstructed coordinates according to</p>
<div class="equation"><latex>u=x\cos\theta+y\sin\theta,\qquad v=-x\sin\theta+y\cos\theta</latex></div>
<p>The t/u/v selections are half-open. Dt, Du and Dv define the accepted
pair-separation box; axis 0, 1 or 2 bins δt, δu or δv respectively.</p>
<h3>Correlation estimator</h3>
<p>For bin <i>j</i>, S<sub>j</sub> is the same-shot pair count and
M<sub>j</sub> is the count from distinct-shot pairs. With N<sub>i</sub> accepted
events in shot <i>i</i> and the user exponent <i>k</i>, the implemented estimator is</p>
<div class="equation"><latex>g^{(2)}_j=\frac{S_j}{M_j}\,
\frac{\sum_{i\ne l}(N_iN_l)^{k/2}}{\sum_iN_i^k}</latex></div>
<p>The numerator of the weight factor sums only ordered pairs in the same mixing group. Each bin with zero mixed counts remains undefined (NaN)
while raw same-shot counts are still shown.</p>
<h3>Fit model</h3>
<div class="equation"><latex>g^{(2)}(\delta q)=b+A\exp[-\delta q^2/(2\sigma^2)]</latex></div>
<p>A, σ and offset are initial fit values. The reported σ is a correlation
width, not automatically a cloud temperature.</p>
"""


XY_HELP_HTML = r"""
<h2>XYProcessor</h2>
<p>Thermometry assumes helium-4. Check the flight time, gravity and drop distance for your apparatus.</p>
<p>Builds one authoritative t-u-v snapshot from accepted reconstructed shots.
Events are stably sorted in time, rotated using the shared θ, and selected with
half-open t/u/v bounds.</p>
<h3>Histogram normalization</h3>
<p>The 2-D density is counts divided by accepted shots, ΔuΔv and the selected
arrival-time duration. TOF, t-u and t-v panels use their corresponding bin widths.
Displayed units are kHz, kHz mm<sup>−1</sup> and kHz mm<sup>−2</sup>.</p>
<h3>Spatial thermometry</h3>
<div class="equation"><latex>F(q)=b+A\exp[-(q-q_0)^2/(2\sigma_q^2)]</latex><br>
<latex>T_q=\frac{m\sigma_q^2}{k_{\mathrm{B}}t_{\mathrm{TOF}}^2}</latex></div>
<p>Cut min/max exclude the interior interval from the Gaussian fit. TOF is an
experimenter-supplied expansion time.</p>
<h3>Arrival-time thermometry</h3>
<p>With τ=t−t₀, drop distance D and gravity g, the fitted model is</p>
<div class="equation"><latex>F(t)=b+A\frac{v_0^2(D+g\tau^2/2)}{\tau^2}
\exp\!\left[-\frac{(g\tau^2/2-D)^2}{v_0^2\tau^2}\right]</latex><br>
<latex>\tau=t-t_0,\qquad T_t=\frac{mv_0^2}{2k_{\mathrm{B}}}</latex></div>
<p>The entered temperature is only a multi-start scale guess; amplitude, t₀ and
baseline are fitted. A fit is rejected when the temperature is not identifiable.</p>
<h3>Real Cloud and additional views</h3>
<p>Show Real Cloud assumes a centred Gaussian transverse cloud with the independent
input T<sub>uv</sub>. Its rms width is σ=t<sub>TOF</sub>√(k<sub>B</sub>T<sub>uv</sub>/m).
For the selected rectangular MCP boundaries, f<sub>MCP</sub> is the product of the
analytic Gaussian probabilities in u and v and N<sub>ideal</sub>=N<sub>MCP</sub>/f<sub>MCP</sub>.
This is an infinite-plane detected-count extrapolation, not an efficiency correction.</p>
<div class="equation"><latex>\sigma=t_{\mathrm{TOF}}\sqrt{\frac{k_{\mathrm{B}}T_{uv}}{m}},
\qquad N_{\mathrm{ideal}}=\frac{N_{\mathrm{MCP}}}{f_{\mathrm{MCP}}}</latex></div>
<p>The 3-D point cloud is a deterministic uniform sample capped at 100,000 accepted
events. The Integrated tab is regenerated from the same current data and fit lines.</p>
"""


OD_HELP_HTML = r"""
<h2>ODSimulator</h2>
<p>Shijie Li, Yash Wath</p>
<p>Models two scalar Gaussian dipole beams for metastable helium. Beam 1 propagates
along laboratory +x; Beam 2 lies in the x-y plane at the entered counter-clockwise
crossing angle. Optical power is P<sub>i</sub>=k<sub>i</sub>V<sub>i</sub>.</p>
<h3>Gaussian beam and optical potential</h3>
<div class="equation"><latex>z_R=\frac{\pi w_0^2}{\lambda},\qquad
w(s)=w_0\sqrt{1+(s/z_R)^2}</latex><br>
<latex>I(r,s)=\frac{2P}{\pi w(s)^2}\exp[-2r^2/w(s)^2]</latex><br>
<latex>U=-\frac{3\pi c^2\Gamma}{2\omega_0^3}
\left(\frac{1}{\omega_0-\omega}+\frac{1}{\omega_0+\omega}\right)I</latex></div>
<p>The displayed potential is U/k<sub>B</sub> in kelvin; it is energy expressed as
a temperature scale, not the gas temperature. The waist w₀ is the intensity
1/e² radius and equals 2σ for the transverse intensity profile.</p>
<h3>Relative beam centres</h3>
<p>The H-beam waist centre defines (0,0,0). V-beam x<sub>0</sub>, y<sub>0</sub>
and z<sub>0</sub> are the laboratory coordinates of the V-beam waist centre,
entered in µm. The total potential uses U<sub>H</sub>(r)+U<sub>V</sub>(r−r<sub>V</sub>).</p>
<h3>Trap centre and frequencies</h3>
<p>The program finds the local minimum r₀ of the combined potential and evaluates
the Hessian H<sub>ij</sub>=∂²U/∂x<sub>i</sub>∂x<sub>j</sub> there. Each red curve
is a quadratic U(q)=c₀+c₁q+c₂q² fitted within the entered half-width about r₀;
the displayed laboratory-axis result is f<sub>fit</sub>=(2π)<sup>−1</sup>√(2c₂/m).
The exact local Hessian and its principal modes are also calculated as numerical
diagnostics. For a displaced pair, laboratory axes need not coincide with those
principal modes.</p>
<p>The x/y/z half-range controls independently set each plot from −Nw₀,max to
+Nw₀,max, where w₀,max is the larger of the two entered beam waists.</p>
<p>Show 3D Potential uses GPU OpenGL to plot U/k<sub>B</sub> over the selected
xy, xz or yz laboratory plane. The omitted coordinate is fixed at zero; for
example, the xy surface is U(x,y,z=0). The same x/y/z ranges set the surface
boundaries. Reopening or changing plane reuses the existing GPU window.</p>
"""


FF_HELP_HTML = r"""
<h2>FFCalculator</h2>
<p>Calculates finite-resolution two-particle correlation observables and ideal-gas
harmonic-trap quantities from three trap frequencies, temperature, detected counts,
TOF and detector resolution.</p>
<h3>Correlation scales and contrast</h3>
<div class="equation"><latex>\ell_i=\frac{h t_{\mathrm{TOF}}f_i}{\sqrt{mk_{\mathrm{B}}T}},\qquad
\sigma_{\mathrm{cloud}}=t_{\mathrm{TOF}}\sqrt{\frac{k_{\mathrm{B}}T}{m}}</latex><br>
<latex>g^{(2)}(0)=1+\prod_{i=x,y}\sqrt{\frac{1+d_i^2/\sigma_{\mathrm{cloud}}^2}
{1+4d_i^2/\ell_i^2}}</latex></div>
<p>The relative SNR is normalized to the reference frequencies, temperature and
counts declared by the model; it is a comparison metric rather than an absolute
noise prediction.</p>
<h3>Atom number and phase-space density</h3>
<div class="equation"><latex>N=\frac{\mathrm{Counts}}{\eta},\qquad
\sigma_i=\sqrt{\frac{k_{\mathrm{B}}T}{m(2\pi f_i)^2}}</latex><br>
<latex>n_0=\frac{N}{(2\pi)^{3/2}\sigma_x\sigma_y\sigma_z},\qquad
\lambda_{\mathrm{dB}}=\frac{h}{\sqrt{2\pi mk_{\mathrm{B}}T}},\qquad
\mathrm{PSD}=n_0\lambda_{\mathrm{dB}}^3</latex></div>
<p>These density results assume a non-interacting thermal gas in a 3-D harmonic trap.
Quantum efficiency η must lie in (0,1].</p>
"""


_LATEX_TAG = re.compile(r"<latex>(.*?)</latex>", re.DOTALL | re.IGNORECASE)
_LATEX_PNG_CACHE = {}


def _latex_png(expression):
    """Render one MathText expression to a transparent high-DPI PNG."""

    expression = " ".join(expression.split())
    if expression not in _LATEX_PNG_CACHE:
        buffer = io.BytesIO()
        with matplotlib.rc_context({"savefig.transparent": True, "savefig.facecolor": "none"}):
            math_to_image(
                f"${expression}$", buffer, format="png", dpi=180,
                prop=FontProperties(size=12), color="#252525",
            )
        _LATEX_PNG_CACHE[expression] = buffer.getvalue()
    return _LATEX_PNG_CACHE[expression]


def _install_help_formulas(browser, html):
    """Replace local ``<latex>`` tags with registered QTextDocument images."""

    document = browser.document()

    def replace(match):
        expression = " ".join(html_module.unescape(match.group(1)).split())
        digest = hashlib.sha256(expression.encode("utf-8")).hexdigest()
        resource_url = QtCore.QUrl(f"help-formula:///{digest}.png")
        image = QtGui.QImage.fromData(_latex_png(expression), "PNG")
        if image.isNull():
            raise ValueError(f"Could not render help formula: {expression}")
        image.setDevicePixelRatio(2.0)
        document.addResource(
            QtGui.QTextDocument.ResourceType.ImageResource,
            resource_url,
            image,
        )
        alt = html_module.escape(expression, quote=True)
        return f'<img src="{resource_url.toString()}" alt="{alt}">'

    return _LATEX_TAG.sub(replace, html)


class HelpDialog(QtWidgets.QDialog):
    """Shared scrollable rich-text help surface for the application and modules."""

    STYLE = """
        body { font-family: sans-serif; font-size: 13px; color: #252525; }
        h2 { font-size: 22px; margin-bottom: 8px; }
        h3 { font-size: 16px; margin-top: 18px; margin-bottom: 5px; }
        p { margin-top: 5px; margin-bottom: 8px; }
        .equation { margin: 8px 18px; padding: 8px 10px;
                    background-color: #f4f5f6; border-left: 3px solid #008b8b; }
    """

    def __init__(self, title, html, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(720, 680)
        layout = QtWidgets.QVBoxLayout(self)
        self.browser = QtWidgets.QTextBrowser(self)
        self.browser.setOpenExternalLinks(True)
        rendered_html = _install_help_formulas(self.browser, html)
        self.browser.setHtml(f"<style>{self.STYLE}</style>{rendered_html}")
        layout.addWidget(self.browser, 1)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Close,
            parent=self,
        )
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
