// Sablon Eslestirme - C++17 / OpenCV 4.14
// Veri seti ile ayni koordinat sisteminde calisir.
// JSON dosyalari yalnizca sonuc degerlendirmesinde kullanilir.
#include <opencv2/opencv.hpp>
#include <opencv2/dnn/dnn.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
using namespace cv;
using namespace std;
namespace fs = std::filesystem;

const fs::path DATASET_PATH =
R"(C:\Users\deniz\Desktop\template_matching_veri_seti)";
const fs::path OUT = "Ciktilar";
const int LINE_X = 480;
ofstream report;

string input(const string& name) { return (DATASET_PATH / name).string(); }
string output(const string& name) { return (OUT / name).string(); }
string fmt(double x, int digits = 3) {
    ostringstream s; s << fixed << setprecision(digits) << x; return s.str();
}
Mat loadGray(const string& name) {
    Mat m = imread(input(name), IMREAD_GRAYSCALE);
    if (m.empty()) throw runtime_error("Dosya acilamadi: " + input(name));
    return m;
}
void saveImage(const string& name, const Mat& image) {
    if (!imwrite(output(name), image)) throw runtime_error("Kaydedilemedi: " + name);
}
FileStorage openJson(const string& name) {
    FileStorage f(input(name), FileStorage::READ | FileStorage::FORMAT_JSON);
    if (!f.isOpened()) throw runtime_error("JSON acilamadi: " + input(name));
    return f;
}
string expectedStatus(const FileNode& cell) {
    string state = (string)cell["durum"];
    if (state == "bos" || state == "kusurlu") return state;
    if (!cell["aci_derece"].empty() &&
        abs((double)cell["aci_derece"]) >= 4) return "ters_egik";
    return "dogru";
}
struct TruthCell { Point center; string state; };
vector<TruthCell> fixtureTruth(const string& stem) {
    FileStorage f = openJson(stem + "_dogru_cevap.json");
    vector<TruthCell> cells;
    for (auto cell : f["cepler"]) {
        FileNode xy = cell["merkez_xy"];
        cells.push_back({ Point((int)xy[0], (int)xy[1]), expectedStatus(cell) });
    }
    if (cells.size() != 24) throw runtime_error("Beklenen 24 cep JSON'da yok.");
    return cells;
}
Point centerOf(const Rect& r) { return Point(r.x + r.width / 2, r.y + r.height / 2); }
Mat colorImage(const Mat& gray) { Mat c; cvtColor(gray, c, COLOR_GRAY2BGR); return c; }
Mat scoreColor(const Mat& score, bool lowIsBest) {
    Mat u, c;
    normalize(score, u, 0, 255, NORM_MINMAX, CV_8U);
    if (lowIsBest) bitwise_not(u, u);
    applyColorMap(u, c, COLORMAP_JET);
    return c;
}
Mat panel(const Mat& image, const string& title) {
    Mat small, b;
    resize(image, small, Size(375, 265), 0, 0, INTER_AREA);
    copyMakeBorder(small, b, 30, 0, 0, 0, BORDER_CONSTANT, Scalar(35, 35, 35));
    putText(b, title, Point(8, 22), FONT_HERSHEY_SIMPLEX, 0.52, Scalar(255, 255, 255), 1, LINE_AA);
    return b;
}
Mat montage6(const vector<Mat>& panels) {
    Mat upper, lower, result;
    vector<Mat> top(panels.begin(), panels.begin() + 3), bottom(panels.begin() + 3, panels.end());
    hconcat(top, upper); hconcat(bottom, lower); vconcat(upper, lower, result);
    return result;
}

// GOREV 1: Alti OpenCV yontemi, ayni goruntu ve sablon.
void singleMatch(const Mat& img, const Mat& templ) {
    const vector<int> methods = { TM_SQDIFF, TM_SQDIFF_NORMED, TM_CCORR,
        TM_CCORR_NORMED, TM_CCOEFF, TM_CCOEFF_NORMED };
    const vector<string> names = { "SQDIFF","SQDIFF_NORMED","CCORR",
        "CCORR_NORMED","CCOEFF","CCOEFF_NORMED" };
    auto truth = fixtureTruth("fikstur_A"); // sadece degerlendirme
    vector<Mat> views, maps;
    report << "\nGOREV 1 - Alti yontem (fikstur_A)\n";
    for (size_t i = 0; i < methods.size(); ++i) {
        Mat score;
        matchTemplate(img, templ, score, methods[i]);
        double mn, mx; Point minP, maxP;
        minMaxLoc(score, &mn, &mx, &minP, &maxP);
        bool low = i < 2;
        Rect box(low ? minP : maxP, templ.size());
        Point c = centerOf(box);
        string status = "cep disi";
        double nearest = 1e9;
        for (auto& cell : truth) {
            double d = norm(c - cell.center);
            if (d < nearest) { nearest = d; status = cell.state; }
        }
        bool correct = nearest <= 10 && status == "dogru";
        report << names[i] << ": merkez=(" << c.x << "," << c.y
            << "), skor=" << fmt(low ? mn : mx) << ", " << (correct ? "DOGRU" : "YANLIS")
            << " (en yakin cep: " << status << ")\n";
        Mat view = colorImage(img);
        rectangle(view, box, correct ? Scalar(0, 255, 0) : Scalar(0, 0, 255), 3);
        circle(view, c, 3, Scalar(0, 255, 255), FILLED);
        views.push_back(panel(view, names[i] + (correct ? " - DOGRU" : " - YANLIS")));
        maps.push_back(panel(scoreColor(score, low), names[i] + " - iyi skor kirmizi"));
    }
    saveImage("1_Alti_Yontem.png", montage6(views));
    saveImage("1_Skor_Haritalari.png", montage6(maps));
    report << "SQDIFF en dusuk, diger yontemler en yuksek skoru secer. "
        "Ham korelasyon aydinlik ve enerji farklarindan etkilenebilir. "
        "Normalize yontemler olcek etkisini azaltir; CCOEFF ortalamayi da cikarir.\n";
}

struct Detection { Rect box; float score; };
vector<Detection> getDetections(const Mat& score, Size size, float threshold, Point offset = Point()) {
    // Yerel tepe noktalari; ayni parcaya ait kutular NMS ile elenir.
    Mat peaks;
    dilate(score, peaks, Mat());
    vector<Rect> boxes; vector<float> scores;
    for (int y = 0; y < score.rows; ++y) {
        const float* s = score.ptr<float>(y);
        const float* p = peaks.ptr<float>(y);
        for (int x = 0; x < score.cols; ++x)
            if (s[x] >= threshold && s[x] >= p[x]) {
                boxes.emplace_back(Point(x, y) + offset, size);
                scores.push_back(s[x]);
            }
    }
    vector<int> indices;
    dnn::NMSBoxes(boxes, scores, threshold - 0.00001f, 0.25f, indices);
    vector<Detection> detections;
    for (int idx : indices) detections.push_back({ boxes[idx],scores[idx] });
    return detections;
}
double centerContrast(const Mat& patch) {
    double center = 0, ring = 0; int cn = 0, rn = 0;
    for (int y = 0; y < patch.rows; ++y) for (int x = 0; x < patch.cols; ++x) {
        int dx = x - patch.cols / 2, dy = y - patch.rows / 2, r2 = dx * dx + dy * dy;
        if (r2 < 25) { center += patch.at<uchar>(y, x); ++cn; }
        if (r2 >= 100 && r2 <= 225) { ring += patch.at<uchar>(y, x); ++rn; }
    }
    return ring / rn - center / cn;
}
struct Rotation { int angle; Mat image; };
vector<Rotation> rotatedTemplates(const Mat& templ) {
    vector<Rotation> bank;
    for (int a = -180; a < 180; a += 2) {
        Mat r;
        if (a == 0) r = templ.clone();
        else warpAffine(templ, r, getRotationMatrix2D(Point2f(templ.cols / 2.f, templ.rows / 2.f), a, 1),
            templ.size(), INTER_LINEAR, BORDER_REPLICATE);
        bank.push_back({ a,r });
    }
    return bank;
}
// GOREV 2: Sabit 4x6 cep duzeni, NMS ve ek yon/delik kontrolu.
// Cep merkezleri fikstur geometrisinden (100 px baslangic, 110 px aralik)
// tanimlandi; etiketler JSON'dan tahmin icin okunmaz.
void fixture(const string& stem, const Mat& img, const Mat& templ, const vector<Rotation>& bank, float threshold) {
    Mat score;
    matchTemplate(img, templ, score, TM_CCOEFF_NORMED);
    auto detections = getDetections(score, templ.size(), threshold);
    Mat view = colorImage(img);
    for (auto& det : detections) rectangle(view, det.box, Scalar(255, 180, 0), 1);
    struct Prediction { Point c; string state; double raw, rot, contrast; int angle; bool nms; };
    vector<Prediction> pred;
    for (int row = 0; row < 4; ++row) for (int col = 0; col < 6; ++col) {
        Point c(100 + 110 * col, 100 + 110 * row);
        Rect box(c.x - templ.cols / 2, c.y - templ.rows / 2, templ.cols, templ.rows);
        Mat patch = img(box);
        double raw = score.at<float>(box.y, box.x);
        double best = -2; int angle = 0;
        for (auto& r : bank) {
            Mat v; matchTemplate(patch, r.image, v, TM_CCOEFF_NORMED);
            double val = v.at<float>(0, 0);
            if (val > best) { best = val; angle = r.angle; }
        }
        bool found = false;
        for (auto& det : detections) if (norm(centerOf(det.box) - c) <= 12) found = true;
        double contrast = centerContrast(patch);
        string status;
        // Bos cepte korelasyon cok dusuk, kusurlu parcada merkez deligi yok.
        // Ters/egik parcayi bulabilmek icin dondurulmus sablonlar kullanilir.
        if (best < 0.35) status = "bos";
        else if (contrast < 20) status = "kusurlu";
        else if (abs(angle) >= 4 && best > raw + 0.025) status = "ters_egik";
        else status = "dogru";
        Scalar color = status == "dogru" ? Scalar(0, 220, 0) :
            status == "bos" ? Scalar(170, 170, 170) :
            status == "kusurlu" ? Scalar(0, 0, 255) : Scalar(0, 180, 255);
        rectangle(view, box, color, 2);
        putText(view, status, Point(box.x - 3, box.y - 5), FONT_HERSHEY_SIMPLEX, .39, color, 1, LINE_AA);
        putText(view, fmt(raw, 2), Point(box.x, box.y + box.height + 14), FONT_HERSHEY_SIMPLEX, .4, color, 1, LINE_AA);
        pred.push_back({ c,status,raw,best,contrast,angle,found });
    }
    // Dogru cevap yalnizca tahminler olustuktan sonra karsilastirilir.
    auto truth = fixtureTruth(stem);
    int correct = 0, rawCount = 0, goodNms = 0, goodTotal = 0;
    string tag = stem + "_esik_" + fmt(threshold, 1);
    ofstream csv(output("2_" + tag + ".csv"));
    if (!csv) throw runtime_error("Fikstur CSV olusturulamadi.");
    csv << "x,y,tahmin,gercek,ham_ncc,yon_ncc,aci,delik_kontrast,nms_tespit\n";
    report << "\nGOREV 2 - " << stem << " esik " << threshold << "\n";
    for (auto& p : pred) {
        string actual = "bilinmiyor";
        for (auto& t : truth) if (t.center == p.c) { actual = t.state; break; }
        correct += (actual == p.state); rawCount += p.nms;
        if (actual == "dogru") { ++goodTotal; goodNms += p.nms; }
        csv << p.c.x << "," << p.c.y << "," << p.state << "," << actual << ","
            << p.raw << "," << p.rot << "," << p.angle << "," << p.contrast << "," << p.nms << "\n";
    }
    report << "NMS kutusu: " << detections.size() << ", NMS ile bulunan cep: " << rawCount
        << ", dogru yonlu tespit: " << goodNms << "/" << goodTotal
        << ", ek yon/delik kontroluyle siniflandirma: " << correct << "/24\n";
    report << "Not: Siniflandirma icin ek kontroller tum ceplere uygulanir; "
        "esik farki ham NMS tespitleri uzerinden ayrica olculur.\n";
    saveImage("2_" + tag + ".png", view);
}

// GOREV 3: Kendi SSD ve merkezlenmis NCC (CCOEFF_NORMED) hesaplarimiz.
// CV_8U piksel degerleri icin int carpim toplami guvenli (68x68x255^2).
Mat my_ssd(const Mat& img, const Mat& templ) {
    Mat result(img.rows - templ.rows + 1, img.cols - templ.cols + 1, CV_32F);
    for (int y = 0; y < result.rows; ++y) {
        float* out = result.ptr<float>(y);
        for (int x = 0; x < result.cols; ++x) {
            int sum = 0;
            for (int j = 0; j < templ.rows; ++j) {
                const uchar* p = img.ptr<uchar>(y + j) + x;
                const uchar* t = templ.ptr<uchar>(j);
                for (int i = 0; i < templ.cols; ++i) { int d = int(p[i]) - int(t[i]); sum += d * d; }
            }
            out[x] = (float)sum;
        }
    }
    return result;
}
Mat my_ncc(const Mat& img, const Mat& templ) {
    // Integral toplamlar pencerenin ortalama/varyansini hizlandirir;
    // capraz carpim ve NCC formulu burada elle hesaplanir.
    Mat sums = Mat::zeros(img.rows + 1, img.cols + 1, CV_64F);
    Mat squares = Mat::zeros(img.rows + 1, img.cols + 1, CV_64F);
    for (int y = 0; y < img.rows; ++y) {
        double rowSum = 0, rowSq = 0;
        const uchar* p = img.ptr<uchar>(y);
        for (int x = 0; x < img.cols; ++x) {
            rowSum += p[x]; rowSq += int(p[x]) * int(p[x]);
            sums.at<double>(y + 1, x + 1) = sums.at<double>(y, x + 1) + rowSum;
            squares.at<double>(y + 1, x + 1) = squares.at<double>(y, x + 1) + rowSq;
        }
    }
    double tSum = 0, tSq = 0, N = double(templ.total());
    for (int y = 0; y < templ.rows; ++y) for (int x = 0; x < templ.cols; ++x) {
        int t = templ.at<uchar>(y, x); tSum += t; tSq += t * t;
    }
    double tVar = tSq - tSum * tSum / N;
    Mat result(img.rows - templ.rows + 1, img.cols - templ.cols + 1, CV_32F);
    for (int y = 0; y < result.rows; ++y) {
        float* out = result.ptr<float>(y);
        int y2 = y + templ.rows;
        for (int x = 0; x < result.cols; ++x) {
            int x2 = x + templ.cols, cross = 0;
            for (int j = 0; j < templ.rows; ++j) {
                const uchar* p = img.ptr<uchar>(y + j) + x;
                const uchar* t = templ.ptr<uchar>(j);
                for (int i = 0; i < templ.cols; ++i) cross += int(p[i]) * int(t[i]);
            }
            double s = sums.at<double>(y2, x2) - sums.at<double>(y, x2) - sums.at<double>(y2, x) + sums.at<double>(y, x);
            double q = squares.at<double>(y2, x2) - squares.at<double>(y, x2) - squares.at<double>(y2, x) + squares.at<double>(y, x);
            double var = max(0.0, q - s * s / N);
            double den = sqrt(tVar * var);
            double ncc = tVar < 1e-9 ? 1.0 : (den > 1e-9 ? (cross - s * tSum / N) / den : 0.0);
            out[x] = (float)clamp(ncc, -1.0, 1.0);
        }
    }
    return result;
}
void manualComparison(const string& stem, const Mat& img, const Mat& templ) {
    auto truth = fixtureTruth(stem);
    for (int method = 0; method < 2; ++method) {
        bool ssd = method == 0;
        string name = ssd ? "SSD" : "NCC";
        TickMeter timer;
        timer.start();
        Mat mine = ssd ? my_ssd(img, templ) : my_ncc(img, templ);
        timer.stop(); double ownMs = timer.getTimeMilli();
        timer.reset(); timer.start();
        Mat reference; matchTemplate(img, templ, reference, ssd ? TM_SQDIFF : TM_CCOEFF_NORMED);
        timer.stop(); double cvMs = timer.getTimeMilli();
        Mat diff; absdiff(mine, reference, diff);
        double maxDiff; minMaxLoc(diff, nullptr, &maxDiff);
        Point aMin, aMax, bMin, bMax; minMaxLoc(mine, nullptr, nullptr, &aMin, &aMax);
        minMaxLoc(reference, nullptr, nullptr, &bMin, &bMax);
        Point a = ssd ? aMin : aMax, b = ssd ? bMin : bMax;
        auto nearestStatus = [&](Point p) {
            Point c = p + Point(templ.cols / 2, templ.rows / 2);
            for (auto& t : truth) if (norm(c - t.center) <= 10) return t.state;
            return string("cep_disinda");
            };
        report << "\nGOREV 3 - " << stem << " " << name
            << "\nManuel: " << ownMs << " ms, OpenCV: " << cvMs << " ms"
            << "\nOrtalama mutlak piksel farki: " << mean(diff)[0] << ", en buyuk: " << maxDiff
            << "\nManuel konum: " << a << " (" << nearestStatus(a) << ")"
            << ", OpenCV konum: " << b << " (" << nearestStatus(b) << ")\n";
        Mat v1 = scoreColor(mine, ssd), v2 = scoreColor(reference, ssd), v3 = scoreColor(diff, false);
        vector<Mat> parts = { panel(v1,"Manuel " + name),panel(v2,"OpenCV " + name),panel(v3,"Mutlak fark (normalize)") };
        Mat combined; hconcat(parts, combined);
        saveImage("3_" + stem + "_" + name + "_karsilastirma.png", combined);
        Mat annotated = colorImage(img);
        rectangle(annotated, Rect(a, templ.size()), Scalar(0, 255, 0), 3);
        rectangle(annotated, Rect(b, templ.size()), Scalar(255, 0, 0), 1);
        saveImage("3_" + stem + "_" + name + "_konum.png", annotated);
    }
}

// GOREV 4/5: Merkez takibi ve tek gecis sayimi.
struct Track { int id; Point2f p; int last; bool counted; };
struct Event { int frame; float y; };
struct Tracker {
    vector<Track> tracks;
    vector<Event> events;
    int nextId = 1;
    vector<pair<int, Detection>> update(const vector<Detection>& detections, float threshold, int frame) {
        vector<Detection> ds;
        for (auto& d : detections) if (d.score >= threshold) ds.push_back(d);
        tracks.erase(remove_if(tracks.begin(), tracks.end(), [&](const Track& t) {return frame - t.last > 8; }), tracks.end());
        struct Pair { double dist; size_t t, d; };
        vector<Pair> pairs;
        for (size_t j = 0; j < tracks.size(); ++j) for (size_t k = 0; k < ds.size(); ++k) {
            Point2f expected = tracks[j].p + Point2f(6.f * (frame - tracks[j].last), 0);
            double d = norm(Point2f(centerOf(ds[k].box)) - expected);
            if (d <= 30) pairs.push_back({ d,j,k });
        }
        sort(pairs.begin(), pairs.end(), [](const Pair& a, const Pair& b) {return a.dist < b.dist; });
        vector<bool> usedT(tracks.size()), usedD(ds.size());
        vector<pair<int, Detection>> visible;
        for (auto& a : pairs) {
            if (usedT[a.t] || usedD[a.d]) continue;
            usedT[a.t] = usedD[a.d] = true;
            Track& t = tracks[a.t];
            Point2f c = centerOf(ds[a.d].box);
            if (!t.counted && t.p.x < LINE_X && c.x >= LINE_X) {
                double fraction = (LINE_X - t.p.x) / (c.x - t.p.x);
                int crossing = t.last + cvRound(fraction * (frame - t.last));
                events.push_back({ crossing,c.y });
                t.counted = true;
            }
            t.p = c; t.last = frame;
            visible.push_back({ t.id,ds[a.d] });
        }
        for (size_t k = 0; k < ds.size(); ++k) if (!usedD[k]) {
            tracks.push_back({ nextId,Point2f(centerOf(ds[k].box)),frame,false });
            visible.push_back({ nextId++,ds[k] });
        }
        return visible;
    }
};
struct TruthEvent { int frame; string type; };
struct Evaluation { int total = 0, targets = 0, square = 0, hex = 0, unknown = 0, missed = 0; };
vector<TruthEvent> videoTruth(const string& stem, int& expected) {
    FileStorage f = openJson(stem + "_dogru_cevap.json");
    expected = (int)f["cizgiyi_gecen_hedef_parca"];
    vector<TruthEvent> result;
    for (auto e : f["gecisler"]) result.push_back({ (int)e["kare"],(string)e["tur"] });
    return result;
}
Evaluation evaluateEvents(const vector<Event>& events, const vector<TruthEvent>& truth, int expected,
    const string& name) {
    Evaluation result; result.total = (int)events.size();
    vector<bool> used(truth.size());
    ofstream csv(output(name + ".csv"));
    if (!csv) throw runtime_error("Gecis CSV olusturulamadi.");
    csv << "tahmin_kare,gercek_kare,eslesen_tur,kare_farki\n";
    for (auto& e : events) {
        int best = -1, dist = 6;
        for (size_t i = 0; i < truth.size(); ++i) {
            int d = abs(e.frame - truth[i].frame);
            if (!used[i] && d < dist) { dist = d; best = (int)i; }
        }
        if (best < 0) { ++result.unknown; csv << e.frame << ",,eslesmedi,\n"; continue; }
        used[best] = true;
        string type = truth[best].type;
        if (type == "hedef") ++result.targets;
        else if (type == "square") ++result.square;
        else if (type == "hex") ++result.hex;
        else ++result.unknown;
        csv << e.frame << "," << truth[best].frame << "," << type << "," << e.frame - truth[best].frame << "\n";
    }
    result.missed = max(0, expected - result.targets);
    return result;
}
void videoTask(const string& stem, const Mat& templ, const string& tag, bool saveVideo) {
    VideoCapture cap(input(stem + ".mp4"));
    if (!cap.isOpened()) throw runtime_error("Video acilamadi: " + stem);
    const vector<float> thresholds = { 0.5f,0.6f,0.7f,0.8f,0.9f };
    vector<Tracker> trackers(thresholds.size());
    double fps = cap.get(CAP_PROP_FPS); if (fps <= 0) fps = 30;
    Mat frame; int index = 0;
    VideoWriter writer; string videoName;
    while (cap.read(frame)) {
        if (frame.empty()) break;
        if (index == 0 && saveVideo) {
            videoName = "4_" + stem + "_" + tag + "_sayim.mp4";
            writer.open(output(videoName), VideoWriter::fourcc('m', 'p', '4', 'v'), fps, frame.size(), true);
            if (!writer.isOpened()) {
                videoName = "4_" + stem + "_" + tag + "_sayim.avi";
                writer.open(output(videoName), VideoWriter::fourcc('M', 'J', 'P', 'G'), fps, frame.size(), true);
            }
            if (!writer.isOpened()) throw runtime_error("Cikti video yazicisi acilamadi.");
        }
        // Bant bolgesi, video goruntusundeki yatay bant sinirlari.
        Rect belt(0, 160, frame.cols, 220);
        Mat gray, score;
        cvtColor(frame(belt), gray, COLOR_BGR2GRAY);
        matchTemplate(gray, templ, score, TM_CCOEFF_NORMED);
        auto detections = getDetections(score, templ.size(), 0.5f, belt.tl());
        vector<pair<int, Detection>> visible;
        for (size_t j = 0; j < thresholds.size(); ++j) {
            auto v = trackers[j].update(detections, thresholds[j], index);
            if (j == 3) visible = move(v); // ana video esigi 0.8
        }
        if (saveVideo) {
            line(frame, Point(LINE_X, 0), Point(LINE_X, frame.rows - 1), Scalar(0, 255, 255), 2);
            for (auto& item : visible) {
                auto& d = item.second;
                rectangle(frame, d.box, Scalar(0, 255, 0), 2);
                circle(frame, centerOf(d.box), 3, Scalar(0, 0, 255), FILLED);
                putText(frame, "ID " + to_string(item.first) + " " + fmt(d.score, 2), d.box.tl() + Point(0, -5),
                    FONT_HERSHEY_SIMPLEX, .45, Scalar(0, 255, 0), 1, LINE_AA);
            }
            rectangle(frame, Rect(0, 0, frame.cols, 65), Scalar(25, 25, 25), FILLED);
            putText(frame, stem + " - " + tag + " - esik: 0.8", Point(15, 22), FONT_HERSHEY_SIMPLEX, .55, Scalar(255, 255, 255), 1, LINE_AA);
            putText(frame, "Sayac: " + to_string(trackers[3].events.size()) + "   Kare: " + to_string(index),
                Point(15, 51), FONT_HERSHEY_SIMPLEX, .75, Scalar(0, 255, 255), 2, LINE_AA);
            writer.write(frame);
            if (index == 300 || index == 599) saveImage("4_" + stem + "_" + tag + "_kare_" + to_string(index) + ".png", frame);
        }
        ++index;
        if (index % 100 == 0) cout << stem << " (" << tag << "): " << index << " kare islendi\n";
    }
    writer.release(); cap.release();
    if (index == 0) throw runtime_error("Video kareleri okunamadi: " + stem);
    // Cevaplar yalnizca video tamamen islendikten sonra yuklenir.
    int expected = 0;
    auto truth = videoTruth(stem, expected);
    ofstream table(output("5_" + stem + "_" + tag + "_esikler.csv"));
    if (!table) throw runtime_error("Esik CSV olusturulamadi.");
    table << "esik,sayilan,gercek_hedef,eslesen_hedef,kacan_hedef,kare_pul,altigen_somun,eslesmeyen,sayim_hatasi\n";
    report << "\nGOREV 4/5 - " << stem << " / " << tag << "\n";
    report << "Kare: " << index << ", gercek hedef: " << expected << ", gecis esleme toleransi: +/-5 kare\n";
    if (saveVideo) report << "Cikti videosu: " << videoName << "\n";
    double firstMiss = -1, highestFalse = -1, highestSquare = -1, highestHex = -1;
    for (size_t j = 0; j < thresholds.size(); ++j) {
        string name = "4_" + stem + "_" + tag + "_gecis_" + fmt(thresholds[j], 1);
        auto e = evaluateEvents(trackers[j].events, truth, expected, name);
        table << fmt(thresholds[j], 1) << "," << e.total << "," << expected << "," << e.targets << "," << e.missed << ","
            << e.square << "," << e.hex << "," << e.unknown << "," << e.total - expected << "\n";
        report << fmt(thresholds[j], 1) << ": sayilan=" << e.total << ", dogru hedef=" << e.targets
            << ", kacan=" << e.missed << ", kare pul=" << e.square << ", altigen=" << e.hex << ", eslesmeyen=" << e.unknown << "\n";
        if (e.missed && firstMiss < 0) firstMiss = thresholds[j];
        if (e.square + e.hex + e.unknown > 0) highestFalse = thresholds[j];
        if (e.square > 0) highestSquare = thresholds[j];
        if (e.hex > 0) highestHex = thresholds[j];
    }
    auto show = [](double x) {return x < 0 ? string("gozlenmedi") : fmt(x, 1); };
    report << "Dusukten yuksege ilk hedef kaybi esigi: " << show(firstMiss) << "\n"
        << "Yuksekten dusuge ilk yanlis sayim esigi: " << show(highestFalse) << "\n"
        << "Kare pulun sayildigi en yuksek esik: " << show(highestSquare) << "\n"
        << "Altigen somunun sayildigi en yuksek esik: " << show(highestHex) << "\n";
}
int main() {
    try {
        if (!fs::is_directory(DATASET_PATH))
            throw runtime_error("Veri seti klasoru bulunamadi: " + DATASET_PATH.string());
        fs::create_directories(OUT);
        report.open(output("sonuclar.txt"));
        if (!report) throw runtime_error("Rapor olusturulamadi.");
        report << fixed << setprecision(4);
        report << "SABLON ESLESTIRME - C++ / OpenCV\n";
        cout << "Gorev 1: Alti yontem\n";
        Mat a = loadGray("fikstur_A.png"), b = loadGray("fikstur_B.png");
        Mat tp = loadGray("sablon_parca.png"), tv = loadGray("sablon_konveyor.png");
        singleMatch(a, tp);
        cout << "Gorev 2: Fikstur doluluk ve yon kontrolu\n";
        auto bank = rotatedTemplates(tp);
        fixture("fikstur_A", a, tp, bank, .8f);
        fixture("fikstur_B", b, tp, bank, .6f);
        fixture("fikstur_B", b, tp, bank, .8f);
        cout << "Gorev 3: Manuel SSD/NCC (biraz surebilir)\n";
        manualComparison("fikstur_A", a, tp);
        manualComparison("fikstur_B", b, tp);
        report << "\nNCC, pencere ve sablon ortalamalarini cikarip varyanslarla normalize eder. "
            "Bu nedenle SSD'ye gore sabit parlaklik/kontrast degisimlerine daha dayaniklidir; "
            "egimli isik, gurultu ve bulaniklik yine sonucu etkileyebilir.\n";
        report.flush();
        cout << "Gorev 4/5: Konveyor sayimlari ve esik analizi\n";
        videoTask("konveyor_kolay", tv, "konveyor_sablonu", true);
        videoTask("konveyor_zor", tv, "konveyor_sablonu", true);
        videoTask("konveyor_zor", tp, "fikstur_sablonu", true);
        report << "\nSablon aranilan sahneden kirpilmalidir: fikstur ve bant farkli arka plan, "
            "kontrast ve parca boyutuna sahiptir. Karsilastirma tablolarinda fark gorulebilir.\n";
        report.close();
        cout << "\nISLEM TAMAMLANDI.\nCiktilar: " << fs::absolute(OUT).string() << endl;
        Mat summary = imread(output("1_Alti_Yontem.png"));
        if (!summary.empty()) { imshow("Alti sablon eslestirme yontemi", summary); waitKey(0); destroyAllWindows(); }
        return 0;
    }
    catch (const exception& e) {
        cerr << "HATA: " << e.what() << endl;
        return 1;
    }
}
