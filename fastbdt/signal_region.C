// signal_region.C -- +-20 sigma box and the asymmetric, rotated ellipse holding 90% of the signal events,
//                    in the (M, deltaE) plane of the signal MC
//   root -l -b -q 'signal_region.C("/scratch2/tau_lhh/eKpi_skim/tau_eKpi_skimntuple.root")'
//   root -l -b -q 'signal_region.C("/scratch2/tau_lhh/eKpi_skim/tau_eKpi_skimntuple.root", "/scratch2/tau_lhh/eKpi_precuts/tau_eKpi_skimntuple.root")'
//   root -l -b -q 'signal_region.C("/scratch2/tau_lhh/eKpi_skim/tau_eKpi_skimntuple.root", "", "", "", "/scratch2/tau_lhh/bdt")'
//   arguments: (file to fit, file to plot [default = file to fit], signal cut [default below], mode label,
//               output folder [default: current folder])
//
//   1. fitFile:  fit M and deltaE (signal candidates)   -> mu, sigma^L, sigma^R for each
//                fit <M> vs deltaE in the core           -> rho = -atan(slope)
//   2. box:      mu - NBOX*sigma^L < var < mu + NBOX*sigma^R      for M and deltaE
//      ellipse:  x = (M-muM) cos(rho) + (dE-muE) sin(rho),   y = -(M-muM) sin(rho) + (dE-muE) cos(rho)
//                x^2/(n dM)^2 + y^2/(n dE)^2 < 1,  dM = sigma_M^L if x<0 else ^R,  dE = sigma_dE^L if y<0 else ^R
//   3. n:        an event is inside if at least one of its signal candidates is inside, i.e. its
//                r = min over candidates of sqrt(x^2/dM^2 + y^2/dE^2) is < n.
//                IN_BOX = true : only candidates inside the box count, and n = the FRAC quantile over the
//                                signal events that have a candidate in the box -> ellipse = 90% of the box events
//                IN_BOX = false: n = the FRAC quantile over ALL signal events (ellipse can be larger than the box)
//                N_FROM_PLOT picks which file sets n
//   Events = blocks of consecutive rows with the same (__experiment__, __run__, __event__, __production__).
//   Output (in the output folder): region_<tag>.pdf (fits, angle fit, full box, zoom), region_<tag>.png (zoom),
//   region_<tag>_angle.png (<M> vs deltaE with the line fit that gives rho), region_<tag>.txt, and signal_region_<mode>.json (mu, sigma^L/R, rho,
//   NBOX, n) which the BDT scripts read (bdt_config.py: region_file, or --region on their command line).
//   The mass branch VAR_M must be the same as `mass` in bdt_config.py (the BDT scripts check this).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include "TFile.h"
#include "TTree.h"
#include "TTreeFormula.h"
#include "TProfile.h"
#include "TF1.h"
#include "TH2D.h"
#include "TGraph.h"
#include "TCanvas.h"
#include "TLegend.h"
#include "TLatex.h"
#include "TStyle.h"
#include "TSystem.h"
#include "TROOT.h"
#include "TMath.h"
#include "TH1.h"
#include "TDirectory.h"
#include "RooRealVar.h"
#include "RooDataSet.h"
#include "RooCrystalBall.h"
#include "RooBifurGauss.h"
#include "RooPlot.h"
#include "RooFitResult.h"
#include "RooMsgService.h"
using namespace RooFit;

// ======================= settings =========================================================
static const char*  TREE   = "taupair";
static const char*  VAR_M  = "tau_sig_InvM";
static const char*  VAR_E  = "tau_sig_deltaE";
static const char*  MODEL  = "acb";                      // "acb" (asymmetric double-sided CB) | "bifur" (bifurcated Gaussian)
static const double M_LO = 1.50, M_HI = 2.00;            // fit ranges [GeV]
static const double E_LO = -0.5, E_HI = 0.5;
static const double ANG_LO = -0.05, ANG_HI = 0.05;       // deltaE core for the <M> vs deltaE line (as fit_angle.C)
static const double NBOX = 20;                           // box half-widths in units of sigma
static const double FRAC = 0.90;                         // fraction of signal events inside the ellipse
static const bool   IN_BOX = true;                      // n from the signal events inside the box (true) or from all (false)
static const bool   N_FROM_PLOT = false;                 // n from the plotted file (true) or from the fitted file (false)
static const bool   LOGZ = true;                         // log colour scale on the full-box page
//  fixed values instead of fits (e.g. to reuse numbers from fit_signal.C / fit_angle.C)
static const bool   USE_FIXED = false;
static const double FIX_MU_M = 1.777, FIX_DML = 0.005, FIX_DMR = 0.004;
static const double FIX_MU_E = 0.000, FIX_DEL = 0.015, FIX_DER = 0.012, FIX_RHO_DEG = -11.3;
// ==========================================================================================

struct Region { double muM, dML, dMR, muE, dEL, dER, rho, eM[3], eE[3]; };

//  "tau_eKpi_skimntuple.root" -> "eKpi"
static TString modeName(TString file)
{
    TString m = gSystem->BaseName(file);
    if (!m.BeginsWith("tau_")) return "";
    m.Remove(0, 4);
    if (m.Index("_") >= 0) m.Remove(m.Index("_"));
    return m;
}

//  "tau_eKpi_skimntuple.root" -> "#tau^{-} #rightarrow e^{-} K^{-} #pi^{+}"
static TString modeLabel(TString file)
{
    TString m = modeName(file);
    TString lep = m.BeginsWith("mu") ? "#mu" : m.BeginsWith("e") ? "e" : "";
    if (!lep.Length()) return "";
    m.Remove(0, lep == "e" ? 1 : 2);
    TString h[2];
    for (int i = 0; i < 2; ++i) {
        if (m.BeginsWith("pi")) { h[i] = "#pi"; m.Remove(0, 2); }
        else if (m.BeginsWith("K")) { h[i] = "K"; m.Remove(0, 1); }
        else return "";
    }
    return "#tau^{-} #rightarrow " + lep + "^{-} " + h[0] + "^{-} " + h[1] + "^{+}";
}

static void beLabel(const TString& lab, double x = 0.17, double y = 0.90)
{
    TLatex tx; tx.SetNDC(); tx.SetTextAlign(13); tx.SetTextFont(42); tx.SetTextSize(0.050);
    tx.DrawLatex(x, y, "#font[72]{Belle II}  Simulation");
    if (lab.Length()) { tx.SetTextSize(0.042); tx.DrawLatex(x, y - 0.065, lab); }
}

// ---- unbinned fit of one variable: returns mu, sigma^L, sigma^R (+ errors), draws one page ----
static void fitPeak(TTree* t, const char* var, const char* title, double lo, double hi, double* out, double* err,
                    TCanvas& c, const TString& pdf, const TString& lab)
{
    RooRealVar x(var, title, lo, hi);
    RooDataSet d("d", "d", RooArgSet(x), Import(*t));
    t->Draw(Form("%s>>hmode_%s(200,%g,%g)", var, var, lo, hi), "", "goff");     // start value of mu: the mode
    TH1* hm = (TH1*)gDirectory->Get(Form("hmode_%s", var));
    const double w = (hi - lo) / 20;
    RooRealVar mu("mu", "#mu", hm ? hm->GetBinCenter(hm->GetMaximumBin()) : 0.5 * (lo + hi), lo, hi);
    delete hm;
    RooRealVar sL("sL", "#sigma^{L}", w / 2, 1e-5, hi - lo), sR("sR", "#sigma^{R}", w / 2, 1e-5, hi - lo);
    RooRealVar aL("aL", "#alpha_{L}", 1.5, 0.1, 10), nL("nL", "n_{L}", 3, 1.01, 100);
    RooRealVar aR("aR", "#alpha_{R}", 1.5, 0.1, 10), nR("nR", "n_{R}", 3, 1.01, 100);
    RooCrystalBall acb("pdf", "", x, mu, sL, sR, aL, nL, aR, nR);
    RooBifurGauss  bif("pdf", "", x, mu, sL, sR);
    RooAbsPdf& p = TString(MODEL) == "bifur" ? (RooAbsPdf&)bif : (RooAbsPdf&)acb;
    RooFitResult* r = p.fitTo(d, Save(), PrintLevel(-1));
    std::cout << Form("%-16s fit status %d covQual %d   mu = %.5f +- %.5f   sigma^L = %.5f +- %.5f   sigma^R = %.5f +- %.5f\n",
                      var, r->status(), r->covQual(), mu.getVal(), mu.getError(), sL.getVal(), sL.getError(), sR.getVal(), sR.getError());
    out[0] = mu.getVal(); out[1] = sL.getVal(); out[2] = sR.getVal();
    err[0] = mu.getError(); err[1] = sL.getError(); err[2] = sR.getError();

    c.cd(); c.Clear(); c.SetLogz(0); c.SetLogy(0); c.SetRightMargin(0.05);
    RooPlot* fr = x.frame(); fr->SetTitle("");
    d.plotOn(fr, Binning(80)); p.plotOn(fr, LineColor(kRed), LineWidth(3));
    fr->GetYaxis()->SetTitle("Candidates / bin"); fr->GetYaxis()->SetTitleOffset(1.3);
    fr->SetMaximum(1.6 * fr->GetMaximum());                // room for the text at the top
    fr->Draw();
    beLabel(lab);
    TLatex tx; tx.SetNDC(); tx.SetTextAlign(13); tx.SetTextFont(42); tx.SetTextSize(0.036);
    tx.DrawLatex(0.60, 0.90, Form("#mu = %.4f #pm %.4f", out[0], err[0]));
    tx.DrawLatex(0.60, 0.85, Form("#sigma^{L} = %.4f #pm %.4f", out[1], err[1]));
    tx.DrawLatex(0.60, 0.80, Form("#sigma^{R} = %.4f #pm %.4f", out[2], err[2]));
    tx.DrawLatex(0.60, 0.75, Form("status %d, covQual %d", r->status(), r->covQual()));
    c.Print(pdf);
    delete fr; delete r;
}

// ---- elliptical radius of one candidate (ellipse <=> r < n) ----
static double ellR(const Region& R, double M, double E)
{
    const double dM = M - R.muM, dE = E - R.muE, c = std::cos(R.rho), s = std::sin(R.rho);
    const double x = dM * c + dE * s, y = -dM * s + dE * c;
    const double sx = x < 0 ? R.dML : R.dMR, sy = y < 0 ? R.dEL : R.dER;
    return std::sqrt(x * x / (sx * sx) + y * y / (sy * sy));
}
static bool inBox(const Region& R, double M, double E)
{
    return R.muM - NBOX * R.dML < M && M < R.muM + NBOX * R.dMR && R.muE - NBOX * R.dEL < E && E < R.muE + NBOX * R.dER;
}

// ---- loop over one file: per signal event the smallest r and "any candidate in the box" ----
//  rEv: smallest r of the event (all candidates), rEvB: smallest r of its candidates inside the box (1e300 if none)
//  out[4]: candidates outside the box with M < lo, M > hi, deltaE < lo, deltaE > hi
struct Scan { std::vector<double> rEv, rEvB, rCand, M, E; long evBox = 0, candBox = 0, out[4] = {0, 0, 0, 0}; };
static Scan scanFile(TTree* t, const char* cut, const Region& R)
{
    Scan S;
    TTreeFormula fc("fc", cut, t), fm("fm", VAR_M, t), fe("fe", VAR_E, t);
    const char* keyName[4] = {"__experiment__", "__run__", "__event__", "__production__"};
    std::vector<TTreeFormula*> fk;
    for (auto k : keyName) if (t->GetBranch(k)) fk.push_back(new TTreeFormula(k, k, t));
    if (fk.size() < 4) std::cout << "WARNING: event-key branches missing -> every candidate counted as one event\n";
    double prev[4] = {-1, -1, -1, -1}, rMin = 1e300, rMinB = 1e300; bool anyBox = false, haveSig = false;
    auto close = [&]() {
        if (haveSig) { S.rEv.push_back(rMin); S.rEvB.push_back(rMinB); S.evBox += anyBox; }
        rMin = rMinB = 1e300; anyBox = false; haveSig = false;
    };
    const Long64_t n = t->GetEntries();
    for (Long64_t i = 0; i < n; ++i) {
        t->LoadTree(i);
        bool newEv = fk.size() < 4;
        for (size_t j = 0; j < fk.size(); ++j) { fk[j]->GetNdata(); const double v = fk[j]->EvalInstance(); if (v != prev[j]) newEv = true; prev[j] = v; }
        if (newEv) close();
        fc.GetNdata();
        if (fc.EvalInstance() == 0) continue;
        fm.GetNdata(); fe.GetNdata();
        const double M = fm.EvalInstance(), E = fe.EvalInstance(), r = ellR(R, M, E);
        const bool b = inBox(R, M, E);
        haveSig = true; rMin = std::min(rMin, r); anyBox |= b;
        if (b) rMinB = std::min(rMinB, r);
        else {
            S.out[0] += M < R.muM - NBOX * R.dML; S.out[1] += M > R.muM + NBOX * R.dMR;
            S.out[2] += E < R.muE - NBOX * R.dEL; S.out[3] += E > R.muE + NBOX * R.dER;
        }
        S.rCand.push_back(r); S.candBox += b; S.M.push_back(M); S.E.push_back(E);
    }
    close();
    for (auto f : fk) delete f;
    return S;
}
static double frac(const std::vector<double>& v, double n) { return v.empty() ? 0 : double(std::count_if(v.begin(), v.end(), [n](double r) { return r < n; })) / v.size(); }

// ---- ellipse / box as graphs in the (M, deltaE) plane ----
static TGraph* ellipse(const Region& R, double n)
{
    TGraph* g = new TGraph(); const double c = std::cos(R.rho), s = std::sin(R.rho);
    for (int i = 0; i <= 400; ++i) {
        const double t = 2 * M_PI * i / 400, ct = std::cos(t), st = std::sin(t);
        const double x = n * (ct < 0 ? R.dML : R.dMR) * ct, y = n * (st < 0 ? R.dEL : R.dER) * st;
        g->SetPoint(i, R.muM + x * c - y * s, R.muE + x * s + y * c);       // inverse rotation
    }
    return g;
}
static TGraph* box(const Region& R)
{
    const double m1 = R.muM - NBOX * R.dML, m2 = R.muM + NBOX * R.dMR, e1 = R.muE - NBOX * R.dEL, e2 = R.muE + NBOX * R.dER;
    const double xs[5] = {m1, m2, m2, m1, m1}, ys[5] = {e1, e1, e2, e2, e1};
    return new TGraph(5, xs, ys);
}

static void drawPage(TCanvas& c, const TString& pdf, const Scan& S, const Region& R, double n, double fEll, double fBox,
                     double x1, double x2, double y1, double y2, bool logz, const TString& lab, const TString& png = "")
{
    static int ih = 0;
    y2 += 0.45 * (y2 - y1);                                // free band at the top for the labels and legend
    TH2D* h = new TH2D(Form("h%d", ih++), "", 100, x1, x2, 100, y1, y2);
    for (size_t i = 0; i < S.M.size(); ++i) h->Fill(S.M[i], S.E[i]);
    c.cd(); c.Clear(); c.SetLogy(0); c.SetLogz(logz); c.SetRightMargin(0.17);
    h->GetXaxis()->SetTitle("M [GeV/#it{c}^{2}]"); h->GetYaxis()->SetTitle("#DeltaE [GeV]"); h->GetZaxis()->SetTitle("Candidates / bin");
    h->GetXaxis()->SetNdivisions(505); h->GetYaxis()->SetTitleOffset(1.35); h->GetZaxis()->SetTitleOffset(1.25);
    gStyle->SetPalette(kBird);
    h->Draw("COLZ");
    TGraph* gb = box(R);        gb->SetLineColor(kBlack); gb->SetLineStyle(2); gb->SetLineWidth(4); gb->Draw("L SAME");
    TGraph* ge = ellipse(R, n); ge->SetLineColor(kRed);   ge->SetLineWidth(3); ge->Draw("L SAME");
    beLabel(lab);
    TLegend* lg = new TLegend(0.17, 0.68, 0.82, 0.79); lg->SetBorderSize(0); lg->SetFillStyle(0); lg->SetTextSize(0.036);
    lg->AddEntry(gb, Form("#pm%g#sigma box: %.1f%% of events", NBOX, 100 * fBox), "l");
    lg->AddEntry(ge, IN_BOX ? Form("Ellipse n = %.2f: %.1f%% (%.1f%% of box)", n, 100 * fEll, 100 * fEll / fBox)
                            : Form("Ellipse n = %.2f: %.1f%% of events", n, 100 * fEll), "l");
    lg->Draw();
    c.RedrawAxis(); c.Print(pdf);
    if (png.Length()) c.SaveAs(png);
}

void signal_region(const char* fitFile, const char* plotFile = "", const char* cutArg = "", const char* label = "",
                   const char* outDir = ".")
{
    const char* cut = strlen(cutArg) ? cutArg : "tau_sig_isSignal == 1 || tau_sig_mcErrors == 2048";   // signal candidates
    gROOT->SetBatch(true);
    RooMsgService::instance().setGlobalKillBelow(RooFit::WARNING);
    gStyle->SetOptStat(0); gStyle->SetOptTitle(0); gStyle->SetPalette(kBird); gStyle->SetNumberContours(255);
    gStyle->SetPadTickX(1); gStyle->SetPadTickY(1); gStyle->SetTextFont(42);
    gStyle->SetLabelFont(42, "XYZ"); gStyle->SetTitleFont(42, "XYZ"); gStyle->SetLabelSize(0.042, "XYZ"); gStyle->SetTitleSize(0.050, "XYZ");
    const TString pFile = strlen(plotFile) ? plotFile : fitFile;
    const TString lab = strlen(label) ? TString(label) : modeLabel(pFile);
    const TString tag = TString(gSystem->BaseName(gSystem->DirName(pFile)));
    const TString dir = TString(outDir) + "/";
    gSystem->mkdir(outDir, kTRUE);
    const TString pdf = dir + "region_" + tag + ".pdf", png = dir + "region_" + tag + ".png", txt = dir + "region_" + tag + ".txt";

    TFile ff(fitFile);
    TTree* tf = ff.IsZombie() ? nullptr : (TTree*)ff.Get(TREE);
    if (!tf) { std::cout << "cannot read the tree '" << TREE << "' of " << fitFile << "\n"; return; }
    TCanvas c("c", "", 800, 700);
    c.SetMargin(0.15, 0.05, 0.13, 0.05);
    c.Print(pdf + "[");

    // ---- 1. region parameters ----
    Region R{};
    if (USE_FIXED) {
        R = {FIX_MU_M, FIX_DML, FIX_DMR, FIX_MU_E, FIX_DEL, FIX_DER, FIX_RHO_DEG * M_PI / 180, {}, {}};
    } else {
        gROOT->cd();
        TTree* sel = tf->CopyTree(cut);                    // signal candidates of the fitted file
        std::cout << "fit file: " << fitFile << "   " << sel->GetEntries() << " signal candidates\n";
        double vM[3], vE[3];
        fitPeak(sel, VAR_M, "M [GeV/#it{c}^{2}]", M_LO, M_HI, vM, R.eM, c, pdf, lab);
        fitPeak(sel, VAR_E, "#DeltaE [GeV]", E_LO, E_HI, vE, R.eE, c, pdf, lab);
        R.muM = vM[0]; R.dML = vM[1]; R.dMR = vM[2]; R.muE = vE[0]; R.dEL = vE[1]; R.dER = vE[2];
        TProfile prof("prof", "", 40, ANG_LO - 0.05, ANG_HI + 0.05);
        sel->Draw(Form("%s:%s>>prof", VAR_M, VAR_E), "", "goff prof");
        TF1 line("line", "[0]*x + [1]", ANG_LO, ANG_HI); line.SetParameters(0, prof.GetMean(2));
        prof.Fit(&line, "QR0");
        R.rho = -std::atan(line.GetParameter(0));
        const double rhoErr = line.GetParError(0) / (1 + std::pow(line.GetParameter(0), 2));   // d(atan a)/da = 1/(1+a^2)
        std::cout << Form("<M> = %.4f DeltaE + %.5f  ->  rho = %.2f +- %.2f deg\n", line.GetParameter(0), line.GetParameter(1),
                          R.rho * 180 / M_PI, rhoErr * 180 / M_PI);

        // ---- page: the angle fit, M vs deltaE in the core with the profile <M> and the fitted line ----
        gROOT->cd();
        const double mLo = R.muM - 10 * R.dML, mHi = R.muM + 10 * R.dMR;
        TH2D ha("h_angle", "", 80, ANG_LO - 0.05, ANG_HI + 0.05, 80, mLo, mHi + 1.1 * (mHi - mLo));   // upper half free for the text
        sel->Draw(Form("%s:%s>>h_angle", VAR_M, VAR_E), "", "goff");
        c.cd(); c.Clear(); c.SetLogy(0); c.SetLogz(1); c.SetRightMargin(0.17);
        ha.GetXaxis()->SetTitle("#DeltaE [GeV]"); ha.GetYaxis()->SetTitle("M [GeV/#it{c}^{2}]"); ha.GetZaxis()->SetTitle("Candidates / bin");
        ha.GetXaxis()->SetNdivisions(505); ha.GetYaxis()->SetTitleOffset(1.45); ha.GetZaxis()->SetTitleOffset(1.25);
        ha.SetMinimum(0.5);
        ha.Draw("COLZ");
        prof.SetMarkerStyle(20); prof.SetMarkerSize(0.8); prof.SetMarkerColor(kBlack); prof.SetLineColor(kBlack);
        prof.Draw("E1 SAME");
        line.SetLineColor(kRed); line.SetLineWidth(3); line.SetRange(ANG_LO, ANG_HI);
        line.Draw("SAME");
        beLabel(lab);
        TLegend la(0.17, 0.66, 0.45, 0.78); la.SetBorderSize(0); la.SetFillStyle(0); la.SetTextSize(0.032);
        la.AddEntry(&prof, "#LTM#GT per #DeltaE bin", "lep"); la.AddEntry(&line, "line fit", "l"); la.Draw();
        TLatex ta; ta.SetNDC(); ta.SetTextAlign(13); ta.SetTextFont(42); ta.SetTextSize(0.030);
        ta.DrawLatex(0.48, 0.79, Form("#LTM#GT = %.4f #DeltaE + %.5f", line.GetParameter(0), line.GetParameter(1)));
        ta.DrawLatex(0.48, 0.745, Form("slope = %.4f #pm %.4f", line.GetParameter(0), line.GetParError(0)));
        ta.DrawLatex(0.48, 0.70, Form("#rho = #minusatan(slope) = %.2f #pm %.2f#circ", R.rho * 180 / M_PI, rhoErr * 180 / M_PI));
        ta.DrawLatex(0.48, 0.655, Form("#chi^{2}/ndf = %.1f / %d", line.GetChisquare(), line.GetNDF()));
        ta.DrawLatex(0.48, 0.61, Form("fit range %g < #DeltaE < %g GeV", ANG_LO, ANG_HI));
        c.RedrawAxis(); c.Print(pdf);
        c.SaveAs(dir + "region_" + tag + "_angle.png");
        delete sel;
    }

    // ---- 2. count signal events, 3. n from the FRAC quantile ----
    const Scan Sf = scanFile(tf, cut, R);
    TFile fp(pFile);
    TTree* tp = pFile == fitFile ? tf : (TTree*)fp.Get(TREE);
    if (!tp) { std::cout << "cannot read the tree '" << TREE << "' of " << pFile << "\n"; c.Print(pdf + "]"); return; }
    const Scan Sp = pFile == fitFile ? Sf : scanFile(tp, cut, R);
    std::vector<double> r;
    for (double x : (N_FROM_PLOT ? Sp : Sf).rEvB) if (!IN_BOX || x < 1e299) r.push_back(x);
    if (!IN_BOX) r = (N_FROM_PLOT ? Sp : Sf).rEv;
    if (r.empty()) { std::cout << "no signal events\n"; c.Print(pdf + "]"); return; }
    std::sort(r.begin(), r.end());
    const double n = r[std::max<long>(0, (long)std::ceil(FRAC * r.size()) - 1)];

    // ---- summary ----
    std::ofstream os(txt);
    auto line = [&](const char* what, const Scan& S) {
        const double nE = std::max<size_t>(1, S.rEv.size()), nC = std::max<size_t>(1, S.rCand.size());
        const double inEll = frac(IN_BOX ? S.rEvB : S.rEv, n) * S.rEv.size();
        TString s = Form("%-8s %8zu signal events: %6.2f%% in box, %6.2f%% in ellipse%s | %8zu candidates: %6.2f%% in box\n",
                         what, S.rEv.size(), 100. * S.evBox / nE, 100 * inEll / nE,
                         IN_BOX ? Form(" (= %.2f%% of the box events)", 100 * inEll / std::max(1L, S.evBox)) : "",
                         S.rCand.size(), 100. * S.candBox / nC);
        s += Form("         signal candidates outside the box: %.2f%% M < lo, %.2f%% M > hi, %.2f%% dE < lo, %.2f%% dE > hi (of all signal candidates)\n",
                  100 * S.out[0] / nC, 100 * S.out[1] / nC, 100 * S.out[2] / nC, 100 * S.out[3] / nC);
        std::cout << s; os << s;
    };
    for (std::ostream* o : {(std::ostream*)&std::cout, (std::ostream*)&os}) {
        *o << Form("fitted: %s\nplotted: %s\ncut: %s\n", fitFile, pFile.Data(), cut)
           << Form("mu_M  = %.5f   sigma_M^L  = %.5f   sigma_M^R  = %.5f\n", R.muM, R.dML, R.dMR)
           << Form("mu_dE = %.5f   sigma_dE^L = %.5f   sigma_dE^R = %.5f\n", R.muE, R.dEL, R.dER)
           << Form("rho = %.3f deg\nbox:  %.5f < M < %.5f,   %.5f < deltaE < %.5f\n", R.rho * 180 / M_PI,
                   R.muM - NBOX * R.dML, R.muM + NBOX * R.dMR, R.muE - NBOX * R.dEL, R.muE + NBOX * R.dER)
           << Form("n = %.4f  (%.0f%% of the signal events %sof the %s file)\n", n, 100 * FRAC, IN_BOX ? "in the box " : "",
                   N_FROM_PLOT ? "plotted" : "fitted");
    }
    line("fitted", Sf);
    if (pFile != fitFile) line("plotted", Sp);

    // ---- the region for the BDT scripts: signal_region_<mode>.json ----
    const TString mode = modeName(fitFile).Length() ? modeName(fitFile) : tag;
    const TString json = dir + "signal_region_" + mode + ".json";
    std::ofstream js(json.Data());
    js << Form("{\n  \"mode\": \"%s\", \"fitted\": \"%s\", \"cut\": \"%s\", \"mass\": \"%s\", \"sigma_e\": \"%s\",\n",
               mode.Data(), fitFile, cut, VAR_M, VAR_E)
       << Form("  \"muM\": %.7g, \"dML\": %.7g, \"dMR\": %.7g,\n", R.muM, R.dML, R.dMR)
       << Form("  \"muE\": %.7g, \"dEL\": %.7g, \"dER\": %.7g,\n", R.muE, R.dEL, R.dER)
       << Form("  \"rho\": %.7g, \"nbox\": %g, \"n\": %.7g, \"frac\": %g, \"n_in_box\": %s, \"n_from\": \"%s\"\n}\n",
               R.rho, NBOX, n, FRAC, IN_BOX ? "true" : "false", N_FROM_PLOT ? "plotted" : "fitted");
    js.close();
    std::cout << "-> " << json << " (region for the BDT scripts)\n";

    // ---- plots: full box, then zoom on the ellipse ----
    const double fEll = frac(IN_BOX ? Sp.rEvB : Sp.rEv, n), fBox = double(Sp.evBox) / Sp.rEv.size();   // fractions of all signal events
    {   // does the ellipse stick out of the box?
        TGraph* g = ellipse(R, n);
        const bool outside = TMath::MinElement(g->GetN(), g->GetX()) < R.muM - NBOX * R.dML || TMath::MaxElement(g->GetN(), g->GetX()) > R.muM + NBOX * R.dMR
                          || TMath::MinElement(g->GetN(), g->GetY()) < R.muE - NBOX * R.dEL || TMath::MaxElement(g->GetN(), g->GetY()) > R.muE + NBOX * R.dER;
        if (outside) std::cout << "WARNING: the ellipse extends beyond the box" << (IN_BOX ? " (only its part inside the box is counted)\n" : "\n");
        delete g;
    }
    const double bm1 = R.muM - NBOX * R.dML, bm2 = R.muM + NBOX * R.dMR, be1 = R.muE - NBOX * R.dEL, be2 = R.muE + NBOX * R.dER;
    const double pm = 0.08 * (bm2 - bm1), pe = 0.08 * (be2 - be1);
    drawPage(c, pdf, Sp, R, n, fEll, fBox, M_LO, M_HI, E_LO, E_HI, LOGZ, lab);
    //drawPage(c, pdf, Sp, R, n, fEll, fBox, bm1 - pm, bm2 + pm, be1 - 3 * pe, be2 + pe, LOGZ, lab);
    TGraph* ge = ellipse(R, n);
    const double zx = 0.6 * (TMath::MaxElement(ge->GetN(), ge->GetX()) - TMath::MinElement(ge->GetN(), ge->GetX()));
    const double zy = 0.6 * (TMath::MaxElement(ge->GetN(), ge->GetY()) - TMath::MinElement(ge->GetN(), ge->GetY()));
    drawPage(c, pdf, Sp, R, n, fEll, fBox, TMath::MinElement(ge->GetN(), ge->GetX()) - zx, TMath::MaxElement(ge->GetN(), ge->GetX()) + zx,
             TMath::MinElement(ge->GetN(), ge->GetY()) - 1.6 * zy, TMath::MaxElement(ge->GetN(), ge->GetY()) + zy, LOGZ, lab, png);
    c.Print(pdf + "]");
    std::cout << "-> " << pdf << " (fits, angle fit, full box, zoom), " << png << " (zoom), "
              << (USE_FIXED ? "" : dir + "region_" + tag + "_angle.png (angle fit), ") << txt << "\n";
}