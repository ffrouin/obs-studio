#include <obs/obs-module.h>
#include <obs/obs.h>
#include <obs/graphics/graphics.h>
#include <obs/graphics/effect.h>
#include <obs/graphics/image-file.h>
#include <obs/graphics/vec2.h>
#include <obs/graphics/vec4.h>
#include "x11-capture.hpp"

#include <opencv2/imgproc.hpp>
#include <opencv2/dnn.hpp>
#include <opencv2/objdetect/face.hpp>
#include <opencv2/video/tracking.hpp>

#include <array>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#ifndef VISION_DEBUG_LOGS
#define VISION_DEBUG_LOGS 0
#endif
#if VISION_DEBUG_LOGS
#define VISION_LOG(...) blog(__VA_ARGS__)
#else
#define VISION_LOG(...) do { } while (0)
#endif

namespace {
constexpr size_t MAX_FACE_BOXES = 10;
constexpr size_t RAW_EMOTION_COUNT = 8;
constexpr size_t DERIVED_EMOTION_COUNT = 5;
constexpr size_t PANEL_EMOTION_COUNT = RAW_EMOTION_COUNT + DERIVED_EMOTION_COUNT;
constexpr size_t EMOTION_MATRIX_OFFSET = 13;
constexpr size_t EMOTION_ATLAS_COUNT = EMOTION_MATRIX_OFFSET +
                                       RAW_EMOTION_COUNT * DERIVED_EMOTION_COUNT;
constexpr size_t MATRIX_CASE_COUNT = RAW_EMOTION_COUNT * DERIVED_EMOTION_COUNT;

struct face_box {
    float x;
    float y;
    float width;
    float height;
    float angle = 0.0f;
    float eye_y = 0.0f;
    float nose_x = 0.0f;
    float motion_score = 0.0f;
    std::array<float, 10> landmarks{};
    std::array<float, RAW_EMOTION_COUNT> emotion_scores{};
    std::array<float, DERIVED_EMOTION_COUNT> derived_emotion_scores{};
    int emotion_displayed = -1;
    std::chrono::steady_clock::time_point emotion_displayed_until{};
    std::deque<int> emotion_queue;
    int emotion_candidate = -1;
    std::chrono::steady_clock::time_point emotion_candidate_since{};
};

struct face_track {
    face_box box;
    face_box velocity = {0.0f, 0.0f, 0.0f, 0.0f};
    int missed = 0;
    std::chrono::steady_clock::time_point first_seen{};
};

struct vision_filter_data {
    obs_source_t *source = nullptr;
    gs_effect_t *effect = nullptr;

    bool face_only = false;

    gs_eparam_t *threshold_param = nullptr;
    gs_eparam_t *strength_param = nullptr;
    gs_eparam_t *outline_color_param = nullptr;
    gs_eparam_t *fill_color_param = nullptr;
    gs_eparam_t *texel_size_param = nullptr;
    gs_eparam_t *color_levels_param = nullptr;
    gs_eparam_t *saturation_param = nullptr;
    gs_eparam_t *fill_strength_param = nullptr;
    gs_eparam_t *comic_strength_param = nullptr;

    gs_eparam_t *face_count_param = nullptr;

    gs_eparam_t *face_box_color_param = nullptr;
    gs_eparam_t *face_box_width_param = nullptr;
    gs_eparam_t *sunglasses_box_param = nullptr;
    gs_eparam_t *sunglasses_angle_param = nullptr;
    gs_eparam_t *sunglasses_image_param = nullptr;
    gs_eparam_t *pirate_hat_box_param = nullptr;
    gs_eparam_t *pirate_hat_angle_param = nullptr;
    gs_eparam_t *pirate_hat_image_param = nullptr;
    gs_eparam_t *clown_mask_box_param = nullptr;
    gs_eparam_t *clown_mask_angle_param = nullptr;
    gs_eparam_t *clown_mask_image_param = nullptr;
    gs_eparam_t *emotion_image_param = nullptr;
    gs_eparam_t *emotion_alpha_param = nullptr;
    gs_eparam_t *emotion_panel_alpha_param = nullptr;
    gs_eparam_t *emotion_panel_count_param = nullptr;
    gs_eparam_t *emotion_panel_corner_param = nullptr;
    gs_eparam_t *emotion_panel_margin_x_param = nullptr;
    gs_eparam_t *emotion_panel_margin_y_param = nullptr;
    std::array<gs_eparam_t *, PANEL_EMOTION_COUNT> emotion_panel_score_params{};
    std::array<gs_eparam_t *, PANEL_EMOTION_COUNT> emotion_panel_icon_params{};
    std::array<gs_eparam_t *, PANEL_EMOTION_COUNT> emotion_box_params{};
    std::array<gs_eparam_t *, PANEL_EMOTION_COUNT> emotion_uv_params{};
    std::array<gs_eparam_t *, MAX_FACE_BOXES> face_box_params{};
    std::array<std::array<gs_eparam_t *, 3>, MAX_FACE_BOXES> landmark_params{};

    double threshold = 0.20;
    double strength = 1.0;
    double color_levels = 4.0;
    double saturation = 1.15;
    double fill_strength = 0.0;
    double comic_strength = 1.0;
    uint32_t color = 0xFF000000;
    uint32_t fill_color = 0xFFFFFFFF;

    bool face_detection = true;
    bool show_face_boxes = true;
    int face_interval = 3;
    double face_scale = 0.5;
    double face_min_size = 0.02;
    double tracking_smoothing = 0.45;
    double tracking_iou = 0.10;
    int tracking_hold = 5;
    bool flip_analysis_vertical = false;
    uint32_t face_box_color = 0xFF00FF00;
    double face_box_width = 0.004;
    bool sunglasses_overlay = false;
    bool pirate_hat_overlay = false;
    bool clown_mask_overlay = false;
    bool darth_vader_overlay = false;
    bool mustache_overlay = false;
    bool emotion_overlay = false;
    double sunglasses_size_ratio = 1.0;
    double pirate_hat_size_ratio = 2.5;
    double clown_mask_size_ratio = 1.10;
    double darth_vader_size_ratio = 3.50;
    double mustache_size_ratio = 0.70;
    double emotion_min_confidence = 0.15;
    double derived_emotion_sensitivity = 2.0;
    int emotion_interval_ms = 500;
    double emotion_size_ratio = 0.75;
    double emotion_alpha = 1.0;
    bool emotion_panel = false;
    double emotion_panel_alpha = 0.90;
    int emotion_panel_corner = 0;
    double emotion_panel_margin_x = 0.02;
    double emotion_panel_margin_y = 0.025;
    std::array<std::atomic<uint64_t>, RAW_EMOTION_COUNT> raw_emotion_panel_counters{};
    std::array<std::atomic<uint64_t>, MATRIX_CASE_COUNT> emotion_panel_counters{};
    gs_image_file_ex_t emotion_image{};
    bool emotion_image_ready = false;
    std::array<int, 3> overlay_slots = {1, 2, 3};
    gs_image_file_ex_t sunglasses_image{};
    gs_image_file_ex_t pirate_hat_image{};
    gs_image_file_ex_t clown_mask_image{};
    gs_image_file_ex_t darth_vader_image{};
    gs_image_file_ex_t mustache_image{};
    bool sunglasses_image_ready = false;
    bool pirate_hat_image_ready = false;
    bool clown_mask_image_ready = false;
    bool darth_vader_image_ready = false;
    bool mustache_image_ready = false;
    std::string sunglasses_custom_path;
    std::string pirate_hat_custom_path;
    std::string clown_mask_custom_path;
    std::string darth_vader_custom_path;
    std::string mustache_custom_path;
    std::string sunglasses_loaded_path;
    std::string pirate_hat_loaded_path;
    std::string clown_mask_loaded_path;
    std::string darth_vader_loaded_path;
    std::string mustache_loaded_path;
    bool sunglasses_candidate_valid = false;
    bool sunglasses_locked = false;
    face_box sunglasses_candidate{};
    face_box sunglasses_locked_box{};
    std::chrono::steady_clock::time_point sunglasses_candidate_since{};
    std::chrono::steady_clock::time_point sunglasses_display_until{};
    bool pirate_hat_candidate_valid = false;
    bool pirate_hat_locked = false;
    face_box pirate_hat_candidate{};
    face_box pirate_hat_locked_box{};
    std::chrono::steady_clock::time_point pirate_hat_candidate_since{};
    std::chrono::steady_clock::time_point pirate_hat_display_until{};
    bool clown_mask_candidate_valid = false;
    bool clown_mask_locked = false;
    face_box clown_mask_candidate{};
    face_box clown_mask_locked_box{};
    std::chrono::steady_clock::time_point clown_mask_candidate_since{};
    std::chrono::steady_clock::time_point clown_mask_display_until{};


    std::mutex detection_mutex;
    std::condition_variable detection_cv;
    cv::Mat pending_bgr;
    bool pending_ready = false;
    std::vector<face_box> latest_faces;
    std::atomic_bool current_detection_present{false};
    std::atomic<uint64_t> last_detection_ns{0};

    std::atomic_bool stopping{false};
    std::thread detector_thread;
    std::thread x11_capture_thread;
    std::atomic<uint64_t> capture_window_id{0};
    std::mutex capture_selection_mutex;
    std::string capture_selection;
    std::atomic<int> crop_top{0};
    std::atomic<int> crop_left{0};
    std::atomic<int> crop_right{0};
    std::atomic<int> crop_height{0};
    uint64_t capture_attempts = 0;
    uint64_t capture_failures = 0;
    uint64_t capture_successes = 0;
    bool crop_logged = false;
    cv::Ptr<cv::FaceDetectorYN> face_detector;
    bool face_detector_ready = false;
    cv::dnn::Net emotion_net;
    bool emotion_net_ready = false;

    uint64_t frame_counter = 0;
    std::atomic<uint64_t> submitted_frames{0};
    std::atomic<uint64_t> processed_frames{0};
    std::atomic<uint64_t> detector_runs{0};
    std::atomic<uint64_t> detection_hits{0};
    std::atomic<uint64_t> accepted_detections{0};
    bool first_frame_logged = false;

    bool source_chain_logged = false;
    bool image_param_logged = false;
};

static const char *contour_filter_name(void *)
{
    return obs_module_text("VisionContourFilter");
}

static const char *face_filter_name(void *)
{
    return obs_module_text("VisionFaceFilter");
}

static void contour_defaults(obs_data_t *settings)
{
    obs_data_set_default_double(settings, "threshold", 0.20);
    obs_data_set_default_double(settings, "strength", 1.0);
    obs_data_set_default_double(settings, "color_levels", 4.0);
    obs_data_set_default_double(settings, "saturation", 1.15);
    obs_data_set_default_double(settings, "fill_strength", 0.0);
    obs_data_set_default_double(settings, "comic_strength", 1.0);
    obs_data_set_default_int(settings, "color", 0xFF000000);
    obs_data_set_default_int(settings, "fill_color", 0xFFFFFFFF);
}

static void face_defaults(obs_data_t *settings)
{
    obs_data_set_default_bool(settings, "face_detection", true);
    obs_data_set_default_int(settings, "face_interval", 3);
    obs_data_set_default_double(settings, "face_scale", 0.5);
    obs_data_set_default_double(settings, "face_min_size", 0.02);
    obs_data_set_default_double(settings, "tracking_smoothing", 0.45);
    obs_data_set_default_double(settings, "tracking_iou", 0.10);
    obs_data_set_default_int(settings, "tracking_hold", 5);
    obs_data_set_default_bool(settings, "flip_analysis_vertical", false);
    obs_data_set_default_double(settings, "face_box_width", 0.004);
    obs_data_set_default_int(settings, "face_box_color", 0xFF00FF00);
    obs_data_set_default_bool(settings, "show_face_boxes", true);
    obs_data_set_default_bool(settings, "sunglasses_overlay", false);
    obs_data_set_default_bool(settings, "pirate_hat_overlay", false);
    obs_data_set_default_bool(settings, "clown_mask_overlay", false);
    obs_data_set_default_bool(settings, "darth_vader_overlay", false);
    obs_data_set_default_bool(settings, "mustache_overlay", false);
    obs_data_set_default_double(settings, "sunglasses_size_ratio", 1.0);
    obs_data_set_default_double(settings, "pirate_hat_size_ratio", 2.5);
    obs_data_set_default_double(settings, "clown_mask_size_ratio", 1.10);
    obs_data_set_default_double(settings, "darth_vader_size_ratio", 3.50);
    obs_data_set_default_double(settings, "mustache_size_ratio", 0.70);
    obs_data_set_default_bool(settings, "use_default_sunglasses", true);
    obs_data_set_default_bool(settings, "use_default_pirate_hat", true);
    obs_data_set_default_bool(settings, "use_default_clown_mask", true);
    obs_data_set_default_bool(settings, "use_default_darth_vader", true);
    obs_data_set_default_bool(settings, "use_default_mustache", true);
    obs_data_set_default_string(settings, "sunglasses_image_path", "");
    obs_data_set_default_string(settings, "pirate_hat_image_path", "");
    obs_data_set_default_string(settings, "clown_mask_image_path", "");
    obs_data_set_default_string(settings, "darth_vader_image_path", "");
    obs_data_set_default_string(settings, "mustache_image_path", "");
    obs_data_set_default_bool(settings, "emotion_overlay", false);
    obs_data_set_default_double(settings, "emotion_min_confidence", 0.15);
    obs_data_set_default_double(settings, "derived_emotion_sensitivity", 2.0);
    obs_data_set_default_int(settings, "emotion_interval_ms", 500);
    obs_data_set_default_double(settings, "emotion_size_ratio", 0.75);
    obs_data_set_default_double(settings, "emotion_alpha", 1.0);
    obs_data_set_default_bool(settings, "emotion_panel", false);
    obs_data_set_default_double(settings, "emotion_panel_alpha", 0.90);
    obs_data_set_default_int(settings, "emotion_panel_corner", 0);
    obs_data_set_default_double(settings, "emotion_panel_margin_x", 0.02);
    obs_data_set_default_double(settings, "emotion_panel_margin_y", 0.025);
    obs_data_set_default_int(settings, "overlay_slot_1", 1);
    obs_data_set_default_int(settings, "overlay_slot_2", 2);
    obs_data_set_default_int(settings, "overlay_slot_3", 3);

}

static obs_properties_t *contour_properties(void *)
{
    obs_properties_t *props = obs_properties_create();
    obs_properties_add_float_slider(props, "threshold", obs_module_text("Threshold"), 0.01, 1.0, 0.01);
    obs_properties_add_float_slider(props, "strength", obs_module_text("Strength"), 0.0, 2.0, 0.01);
    obs_properties_add_float_slider(props, "color_levels", obs_module_text("ColorLevels"), 2.0, 16.0, 1.0);
    obs_properties_add_float_slider(props, "saturation", obs_module_text("Saturation"), 0.0, 2.0, 0.01);
    obs_properties_add_float_slider(props, "comic_strength", obs_module_text("ComicStrength"), 0.0, 1.0, 0.01);
    obs_properties_add_float_slider(props, "fill_strength", obs_module_text("FillStrength"), 0.0, 1.0, 0.01);
    obs_properties_add_color(props, "color", obs_module_text("OutlineColor"));
    obs_properties_add_color(props, "fill_color", obs_module_text("FillColor"));
    return props;
}

static obs_properties_t *face_properties(void *)
{
    obs_properties_t *props = obs_properties_create();
    obs_properties_t *detector = obs_properties_create();
    obs_properties_t *masks = obs_properties_create();
    obs_properties_t *emojis = obs_properties_create();

    obs_properties_add_bool(detector, "face_detection", obs_module_text("FaceDetection"));
    obs_properties_add_bool(detector, "show_face_boxes", obs_module_text("ShowFaceBoxes"));
    obs_properties_add_int_slider(detector, "face_interval", obs_module_text("FaceInterval"), 1, 10, 1);
    obs_properties_add_float_slider(detector, "face_scale", obs_module_text("FaceScale"), 0.20, 1.0, 0.05);
    obs_properties_add_float_slider(detector, "face_min_size", obs_module_text("FaceMinSize"), 0.001, 0.30, 0.001);
    obs_properties_add_float_slider(detector, "tracking_smoothing", obs_module_text("TrackingSmoothing"), 0.05, 1.0, 0.05);
    obs_properties_add_float_slider(detector, "tracking_iou", obs_module_text("TrackingIou"), 0.05, 0.80, 0.05);
    obs_properties_add_int_slider(detector, "tracking_hold", obs_module_text("TrackingHold"), 0, 10, 1);
    obs_properties_add_bool(detector, "flip_analysis_vertical", obs_module_text("FlipAnalysisVertical"));
    obs_properties_add_float_slider(detector, "face_box_width", obs_module_text("FaceBoxWidth"), 0.001, 0.02, 0.001);
    obs_properties_add_color(detector, "face_box_color", obs_module_text("FaceBoxColor"));

    obs_properties_add_bool(masks, "sunglasses_overlay", obs_module_text("SunglassesOverlay"));
    obs_properties_add_float_slider(masks, "sunglasses_size_ratio", obs_module_text("SunglassesSize"), 0.10, 4.00, 0.05);
    obs_properties_add_bool(masks, "use_default_sunglasses", obs_module_text("UseDefaultSunglasses"));
    obs_properties_add_path(masks, "sunglasses_image_path", obs_module_text("SunglassesImage"),
                            OBS_PATH_FILE, "PNG files (*.png);;All files (*.*)", nullptr);
    obs_properties_add_bool(masks, "pirate_hat_overlay", obs_module_text("PirateHatOverlay"));
    obs_properties_add_float_slider(masks, "pirate_hat_size_ratio", obs_module_text("PirateHatSize"), 0.10, 5.00, 0.05);
    obs_properties_add_bool(masks, "use_default_pirate_hat", obs_module_text("UseDefaultPirateHat"));
    obs_properties_add_path(masks, "pirate_hat_image_path", obs_module_text("PirateHatImage"),
                            OBS_PATH_FILE, "PNG files (*.png);;All files (*.*)", nullptr);
    obs_properties_add_bool(masks, "clown_mask_overlay", obs_module_text("ClownMaskOverlay"));
    obs_properties_add_float_slider(masks, "clown_mask_size_ratio", obs_module_text("ClownMaskSize"), 0.10, 4.00, 0.05);
    obs_properties_add_bool(masks, "use_default_clown_mask", obs_module_text("UseDefaultClownMask"));
    obs_properties_add_path(masks, "clown_mask_image_path", obs_module_text("ClownMaskImage"),
                            OBS_PATH_FILE, "PNG files (*.png);;All files (*.*)", nullptr);
    obs_properties_add_bool(masks, "darth_vader_overlay", obs_module_text("DarthVaderOverlay"));
    obs_properties_add_float_slider(masks, "darth_vader_size_ratio", obs_module_text("DarthVaderSize"), 0.10, 5.00, 0.05);
    obs_properties_add_bool(masks, "use_default_darth_vader", obs_module_text("UseDefaultDarthVader"));
    obs_properties_add_path(masks, "darth_vader_image_path", obs_module_text("DarthVaderImage"),
                            OBS_PATH_FILE, "PNG files (*.png);;All files (*.*)", nullptr);
    obs_properties_add_bool(masks, "mustache_overlay", obs_module_text("MustacheOverlay"));
    obs_properties_add_float_slider(masks, "mustache_size_ratio", obs_module_text("MustacheSize"), 0.10, 3.00, 0.05);
    obs_properties_add_bool(masks, "use_default_mustache", obs_module_text("UseDefaultMustache"));
    obs_properties_add_path(masks, "mustache_image_path", obs_module_text("MustacheImage"),
                            OBS_PATH_FILE, "PNG files (*.png);;All files (*.*)", nullptr);
    for (int slot = 1; slot <= 3; ++slot) {
        const std::string name = "overlay_slot_" + std::to_string(slot);
        obs_property_t *list = obs_properties_add_list(
            masks, name.c_str(), obs_module_text((std::string("OverlaySlot") + std::to_string(slot)).c_str()),
            OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
        obs_property_list_add_int(list, obs_module_text("OverlayNone"), 0);
        obs_property_list_add_int(list, obs_module_text("OverlaySunglasses"), 1);
        obs_property_list_add_int(list, obs_module_text("OverlayPirateHat"), 2);
        obs_property_list_add_int(list, obs_module_text("OverlayClownMask"), 3);
        obs_property_list_add_int(list, obs_module_text("OverlayDarkVador"), 4);
        obs_property_list_add_int(list, obs_module_text("OverlayMustache"), 5);
    }

    obs_properties_add_bool(emojis, "emotion_overlay", obs_module_text("EmotionOverlay"));
    obs_properties_add_float_slider(emojis, "emotion_min_confidence",
                                    obs_module_text("EmotionMinConfidence"), 0.10, 0.90, 0.05);
    obs_properties_add_float_slider(emojis, "derived_emotion_sensitivity",
                                    obs_module_text("DerivedEmotionSensitivity"), 0.10, 5.00, 0.05);
    obs_properties_add_int_slider(emojis, "emotion_interval_ms",
                                  obs_module_text("EmotionIntervalMs"), 200, 2000, 100);
    obs_properties_add_float_slider(emojis, "emotion_size_ratio",
                                    obs_module_text("EmotionSizeRatio"), 0.10, 2.00, 0.05);
    obs_properties_add_float_slider(emojis, "emotion_alpha",
                                    obs_module_text("EmotionAlpha"), 0.0, 1.0, 0.05);
    obs_properties_add_bool(emojis, "emotion_panel", obs_module_text("EmotionPanel"));
    obs_properties_add_float_slider(emojis, "emotion_panel_alpha",
                                    obs_module_text("EmotionPanelAlpha"), 0.0, 1.0, 0.05);
    obs_property_t *corner = obs_properties_add_list(
        emojis, "emotion_panel_corner", obs_module_text("EmotionPanelCorner"),
        OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
    obs_property_list_add_int(corner, obs_module_text("EmotionPanelTopRight"), 0);
    obs_property_list_add_int(corner, obs_module_text("EmotionPanelTopLeft"), 1);
    obs_property_list_add_int(corner, obs_module_text("EmotionPanelBottomRight"), 2);
    obs_property_list_add_int(corner, obs_module_text("EmotionPanelBottomLeft"), 3);
    obs_properties_add_float_slider(emojis, "emotion_panel_margin_x",
                                    obs_module_text("EmotionPanelMarginX"), 0.0, 0.20, 0.005);
    obs_properties_add_float_slider(emojis, "emotion_panel_margin_y",
                                    obs_module_text("EmotionPanelMarginY"), 0.0, 0.20, 0.005);

    obs_properties_add_group(props, "yunet_detector_settings",
                             obs_module_text("YuNetDetectorSettings"), OBS_GROUP_NORMAL, detector);
    obs_properties_add_group(props, "mask_overlay_settings",
                             obs_module_text("MaskOverlaySettings"), OBS_GROUP_NORMAL, masks);
    obs_properties_add_group(props, "emoji_settings",
                             obs_module_text("EmojiSettings"), OBS_GROUP_NORMAL, emojis);
    return props;
}

static void contour_update(void *data, obs_data_t *settings)
{
    auto *filter = static_cast<vision_filter_data *>(data);
    filter->threshold = obs_data_get_double(settings, "threshold");
    filter->strength = obs_data_get_double(settings, "strength");
    filter->color_levels = obs_data_get_double(settings, "color_levels");
    filter->saturation = obs_data_get_double(settings, "saturation");
    filter->fill_strength = obs_data_get_double(settings, "fill_strength");
    filter->comic_strength = obs_data_get_double(settings, "comic_strength");
    filter->color = static_cast<uint32_t>(obs_data_get_int(settings, "color"));
    filter->fill_color = static_cast<uint32_t>(obs_data_get_int(settings, "fill_color"));
}

static char *overlay_path(obs_data_t *settings, const char *setting_name,
                          const char *use_default_name,
                          const char *default_relative_path)
{
    if (obs_data_get_bool(settings, use_default_name))
        return obs_module_file(default_relative_path);
    const char *custom = obs_data_get_string(settings, setting_name);
    if (custom && *custom)
        return bstrdup(custom);
    return obs_module_file(default_relative_path);
}

static void reload_overlay_image(gs_image_file_ex_t *image, bool *ready,
                                 std::string *loaded_path,
                                 const std::string &custom_path,
                                 const char *default_relative_path,
                                 const char *label)
{
    (void)label;
    if (*loaded_path == custom_path)
        return;

    char *path = custom_path.empty() ? obs_module_file(default_relative_path)
                                     : bstrdup(custom_path.c_str());
    obs_enter_graphics();
    gs_image_file_ex_free(image);
    gs_image_file_ex_init(image, path, GS_IMAGE_ALPHA_STRAIGHT);
    gs_image_file_ex_init_texture(image);
    obs_leave_graphics();
    *ready = image->loaded && image->texture != nullptr;
    if (!*ready && !custom_path.empty()) {
        bfree(path);
        path = obs_module_file(default_relative_path);
        obs_enter_graphics();
        gs_image_file_ex_free(image);
        gs_image_file_ex_init(image, path, GS_IMAGE_ALPHA_STRAIGHT);
        gs_image_file_ex_init_texture(image);
        obs_leave_graphics();
        *ready = image->loaded && image->texture != nullptr;
        VISION_LOG(LOG_WARNING, "Could not load custom %s image; using default", label);
    }
    if (!*ready)
        VISION_LOG(LOG_WARNING, "Could not load %s image: %s", label, path);
    else
        VISION_LOG(LOG_INFO, "Loaded %s image texture %ux%u", label, image->cx, image->cy);
    *loaded_path = custom_path;
    bfree(path);
}

static void face_update(void *data, obs_data_t *settings)
{
    auto *filter = static_cast<vision_filter_data *>(data);
    filter->sunglasses_custom_path = obs_data_get_bool(settings, "use_default_sunglasses")
        ? "" : obs_data_get_string(settings, "sunglasses_image_path");
    filter->pirate_hat_custom_path = obs_data_get_bool(settings, "use_default_pirate_hat")
        ? "" : obs_data_get_string(settings, "pirate_hat_image_path");
    filter->clown_mask_custom_path = obs_data_get_bool(settings, "use_default_clown_mask")
        ? "" : obs_data_get_string(settings, "clown_mask_image_path");
    filter->darth_vader_custom_path = obs_data_get_bool(settings, "use_default_darth_vader")
        ? "" : obs_data_get_string(settings, "darth_vader_image_path");
    filter->mustache_custom_path = obs_data_get_bool(settings, "use_default_mustache")
        ? "" : obs_data_get_string(settings, "mustache_image_path");
    reload_overlay_image(&filter->sunglasses_image, &filter->sunglasses_image_ready,
                         &filter->sunglasses_loaded_path, filter->sunglasses_custom_path,
                         "images/sunglasses.png", "sunglasses");
    reload_overlay_image(&filter->pirate_hat_image, &filter->pirate_hat_image_ready,
                         &filter->pirate_hat_loaded_path, filter->pirate_hat_custom_path,
                         "images/pirate_hat.png", "pirate hat");
    reload_overlay_image(&filter->clown_mask_image, &filter->clown_mask_image_ready,
                         &filter->clown_mask_loaded_path, filter->clown_mask_custom_path,
                         "images/clown_mask.png", "clown mask");
    reload_overlay_image(&filter->darth_vader_image, &filter->darth_vader_image_ready,
                         &filter->darth_vader_loaded_path, filter->darth_vader_custom_path,
                         "images/darth_vader_mask.png", "Dark Vador");
    reload_overlay_image(&filter->mustache_image, &filter->mustache_image_ready,
                         &filter->mustache_loaded_path, filter->mustache_custom_path,
                         "images/mustache.png", "mustache");
    filter->face_detection = obs_data_get_bool(settings, "face_detection");
    filter->show_face_boxes = obs_data_get_bool(settings, "show_face_boxes");
    filter->face_interval = static_cast<int>(obs_data_get_int(settings, "face_interval"));
    filter->face_scale = obs_data_get_double(settings, "face_scale");
    filter->face_min_size = obs_data_get_double(settings, "face_min_size");
    filter->tracking_smoothing = obs_data_get_double(settings, "tracking_smoothing");
    filter->tracking_iou = std::max(0.05, obs_data_get_double(settings, "tracking_iou"));
    filter->tracking_hold = std::max(0, static_cast<int>(obs_data_get_int(settings, "tracking_hold")));
    // The proven OBS/XComposite path already uses the same vertical origin as
    // the shader. Keep this diagnostic-only option disabled to avoid applying
    // a stale persisted flip to the live coordinate mapping.
    filter->flip_analysis_vertical = false;
    filter->face_box_width = obs_data_get_double(settings, "face_box_width");
    filter->face_box_color = static_cast<uint32_t>(obs_data_get_int(settings, "face_box_color"));
    filter->sunglasses_overlay = obs_data_get_bool(settings, "sunglasses_overlay");
    filter->pirate_hat_overlay = obs_data_get_bool(settings, "pirate_hat_overlay");
    filter->clown_mask_overlay = obs_data_get_bool(settings, "clown_mask_overlay");
    filter->darth_vader_overlay = obs_data_get_bool(settings, "darth_vader_overlay");
    filter->mustache_overlay = obs_data_get_bool(settings, "mustache_overlay");
    filter->sunglasses_size_ratio = std::clamp(obs_data_get_double(settings, "sunglasses_size_ratio"), 0.10, 4.00);
    filter->pirate_hat_size_ratio = std::clamp(obs_data_get_double(settings, "pirate_hat_size_ratio"), 0.10, 5.00);
    filter->clown_mask_size_ratio = std::clamp(obs_data_get_double(settings, "clown_mask_size_ratio"), 0.10, 4.00);
    filter->darth_vader_size_ratio = std::clamp(obs_data_get_double(settings, "darth_vader_size_ratio"), 0.10, 5.00);
    filter->mustache_size_ratio = std::clamp(obs_data_get_double(settings, "mustache_size_ratio"), 0.10, 3.00);
    filter->emotion_overlay = obs_data_get_bool(settings, "emotion_overlay");
    filter->emotion_min_confidence = std::clamp(
        obs_data_get_double(settings, "emotion_min_confidence"), 0.10, 0.90);
    filter->derived_emotion_sensitivity = std::clamp(
        obs_data_get_double(settings, "derived_emotion_sensitivity"), 0.10, 5.00);
    filter->emotion_interval_ms = static_cast<int>(obs_data_get_int(settings, "emotion_interval_ms"));
    filter->emotion_size_ratio = std::clamp(obs_data_get_double(settings, "emotion_size_ratio"), 0.10, 2.00);
    filter->emotion_alpha = std::clamp(obs_data_get_double(settings, "emotion_alpha"), 0.0, 1.0);
    filter->emotion_panel = obs_data_get_bool(settings, "emotion_panel");
    filter->emotion_panel_alpha = std::clamp(obs_data_get_double(settings, "emotion_panel_alpha"), 0.0, 1.0);
    filter->emotion_panel_corner = std::clamp(static_cast<int>(obs_data_get_int(settings, "emotion_panel_corner")), 0, 3);
    filter->emotion_panel_margin_x = std::clamp(obs_data_get_double(settings, "emotion_panel_margin_x"), 0.0, 0.20);
    filter->emotion_panel_margin_y = std::clamp(obs_data_get_double(settings, "emotion_panel_margin_y"), 0.0, 0.20);
    for (size_t i = 0; i < filter->overlay_slots.size(); ++i) {
        const std::string name = "overlay_slot_" + std::to_string(i + 1);
        filter->overlay_slots[i] = static_cast<int>(obs_data_get_int(settings, name.c_str()));
    }

}

static float box_iou(const face_box &a, const face_box &b)
{
    const float left = std::max(a.x, b.x);
    const float top = std::max(a.y, b.y);
    const float right = std::min(a.x + a.width, b.x + b.width);
    const float bottom = std::min(a.y + a.height, b.y + b.height);
    const float intersection = std::max(0.0f, right - left) *
                               std::max(0.0f, bottom - top);
    const float area_a = a.width * a.height;
    const float area_b = b.width * b.height;
    const float union_area = area_a + area_b - intersection;
    return union_area > 0.0f ? intersection / union_area : 0.0f;
}

static std::vector<face_box> update_tracks(std::vector<face_track> &tracks,
                                           const std::vector<face_box> &detections,
                                           float smoothing, float minimum_iou,
                                           int max_missed,
                                           std::chrono::steady_clock::time_point now)
{
    std::vector<bool> used(detections.size(), false);
    const float alpha = std::clamp(smoothing, 0.05f, 1.0f);

    for (face_track &track : tracks) {
        int best_index = -1;
        float best_iou = minimum_iou;
        for (size_t i = 0; i < detections.size(); ++i) {
            if (!used[i]) {
                const float overlap = box_iou(track.box, detections[i]);
                if (overlap > best_iou) {
                    best_iou = overlap;
                    best_index = static_cast<int>(i);
                }
            }
        }

        if (best_index >= 0) {
            const face_box &target = detections[best_index];
            const float reference_size = std::max(track.box.width, 0.01f);
            const float translation = std::hypot(target.x - track.box.x,
                                                 target.y - track.box.y) /
                                      reference_size;
            const float rotation = std::abs(target.angle - track.box.angle) / 0.50f;
            const float scale_change = std::abs(target.width - track.box.width) /
                                       reference_size;
            const float instantaneous_motion = std::clamp(
                translation * 15.0f + rotation * 1.5f + scale_change * 8.0f,
                0.0f, 1.0f);
            track.velocity = {
                (target.x - track.box.x) * 0.5f,
                (target.y - track.box.y) * 0.5f,
                (target.width - track.box.width) * 0.5f,
                (target.height - track.box.height) * 0.5f,
            };
            track.box.x += (target.x - track.box.x) * alpha;
            track.box.y += (target.y - track.box.y) * alpha;
            track.box.width += (target.width - track.box.width) * alpha;
            track.box.height += (target.height - track.box.height) * alpha;
            track.box.angle += (target.angle - track.box.angle) * alpha;
            track.box.eye_y += (target.eye_y - track.box.eye_y) * alpha;
            track.box.nose_x += (target.nose_x - track.box.nose_x) * alpha;
            track.box.motion_score +=
                (instantaneous_motion - track.box.motion_score) * 0.15f;
            for (size_t i = 0; i < track.box.landmarks.size(); ++i)
                track.box.landmarks[i] += (target.landmarks[i] - track.box.landmarks[i]) * alpha;
            const float emotion_sum = std::accumulate(
                target.emotion_scores.begin(), target.emotion_scores.end(), 0.0f);
            if (emotion_sum > 0.0f) {
                for (size_t i = 0; i < track.box.emotion_scores.size(); ++i)
                    track.box.emotion_scores[i] +=
                        (target.emotion_scores[i] - track.box.emotion_scores[i]) * alpha;
            }
            if (track.missed > 0)
                track.first_seen = now;
            track.missed = 0;
            used[best_index] = true;
        } else {
            track.box.x += track.velocity.x;
            track.box.y += track.velocity.y;
            track.box.width += track.velocity.width;
            track.box.height += track.velocity.height;
            track.velocity.x *= 0.8f;
            track.velocity.y *= 0.8f;
            track.velocity.width *= 0.8f;
            track.velocity.height *= 0.8f;
            track.box.motion_score *= 0.85f;
            ++track.missed;
        }
    }

    for (size_t i = 0; i < detections.size(); ++i) {
        if (!used[i])
            tracks.push_back({detections[i], {}, 0, now});
    }

    tracks.erase(std::remove_if(tracks.begin(), tracks.end(),
                                [max_missed](const face_track &track) {
                                    return track.missed > max_missed;
                                }),
                 tracks.end());

    std::vector<face_box> result;
    result.reserve(std::min(tracks.size(), MAX_FACE_BOXES));
    constexpr auto minimum_lifetime = std::chrono::milliseconds(60);
    for (const face_track &track : tracks) {
        if (result.size() == MAX_FACE_BOXES)
            break;
        if (track.first_seen == std::chrono::steady_clock::time_point{} ||
            now - track.first_seen < minimum_lifetime)
            continue;
        result.push_back(track.box);
    }
    return result;
}

static int dominant_emotion(const face_box &face, float minimum_confidence)
{
    const auto best = std::max_element(face.emotion_scores.begin(),
                                       face.emotion_scores.end());
    if (best == face.emotion_scores.end() || *best < minimum_confidence)
        return -1;
    return static_cast<int>(std::distance(face.emotion_scores.begin(), best));
}

static void advance_emotion_queue(face_box &face,
                                  std::chrono::steady_clock::time_point now)
{
    if (face.emotion_displayed >= 0 && now < face.emotion_displayed_until)
        return;
    if (!face.emotion_queue.empty()) {
        face.emotion_displayed = face.emotion_queue.front();
        face.emotion_queue.pop_front();
        face.emotion_displayed_until = now + std::chrono::milliseconds(500);
    } else {
        // Keep the accepted emotion until the next analysis result confirms
        // that it should be replaced or cleared.
    }
}

static bool update_emotion_state(face_box &face, int observed,
                                 std::chrono::steady_clock::time_point now)
{
    advance_emotion_queue(face, now);
    if (observed < 0) {
        face.emotion_candidate = -1;
        if (face.emotion_displayed >= 0 && now >= face.emotion_displayed_until) {
            face.emotion_displayed = -1;
            face.emotion_displayed_until = {};
            face.emotion_queue.clear();
        }
        return false;
    }
    if (observed != face.emotion_candidate) {
        face.emotion_candidate = observed;
        face.emotion_candidate_since = now;
        return false;
    }
    if (now - face.emotion_candidate_since >= std::chrono::milliseconds(500)) {
        if (face.emotion_displayed < 0 || now >= face.emotion_displayed_until) {
            face.emotion_displayed = observed;
            face.emotion_displayed_until = now + std::chrono::milliseconds(500);
            return true;
        } else if (observed != face.emotion_displayed &&
                   std::find(face.emotion_queue.begin(), face.emotion_queue.end(), observed) ==
                       face.emotion_queue.end()) {
            face.emotion_queue.push_back(observed);
            return true;
        }
    }
    return false;
}

static std::array<float, RAW_EMOTION_COUNT> infer_emotion(vision_filter_data *filter,
                                          const cv::Mat &bgr,
                                          const face_box &face)
{
    std::array<float, RAW_EMOTION_COUNT> scores{};
    if (!filter->emotion_net_ready || bgr.empty())
        return scores;

    const int left = std::clamp(static_cast<int>(face.x * bgr.cols), 0, bgr.cols - 1);
    const int top = std::clamp(static_cast<int>(face.y * bgr.rows), 0, bgr.rows - 1);
    const int width = std::max(1, std::min(static_cast<int>(face.width * bgr.cols), bgr.cols - left));
    const int height = std::max(1, std::min(static_cast<int>(face.height * bgr.rows), bgr.rows - top));
    cv::Mat aligned;
    cv::resize(bgr(cv::Rect(left, top, width, height)), aligned, cv::Size(112, 112));

    cv::Mat gray;
    cv::cvtColor(aligned, gray, cv::COLOR_BGR2GRAY);
    cv::Mat blob = cv::dnn::blobFromImage(gray, 1.0,
                                          cv::Size(64, 64),
                                          cv::Scalar(), false, false,
                                          CV_32F);
    filter->emotion_net.setInput(blob);
    const cv::Mat output = filter->emotion_net.forward();
    if (output.total() < scores.size())
        return scores;
    const float *values = output.ptr<float>();
    float maximum = values[0];
    for (size_t i = 1; i < scores.size(); ++i)
        maximum = std::max(maximum, values[i]);
    float sum = 0.0f;
    for (size_t i = 0; i < scores.size(); ++i) {
        scores[i] = std::exp(values[i] - maximum);
        sum += scores[i];
    }
    if (sum > 0.0f)
        for (float &score : scores)
            score /= sum;
    return scores;
}

static float derived_threshold_for_settings(float minimum_confidence,
                                            float sensitivity)
{
    return std::clamp(minimum_confidence /
                          std::max(0.10f, sensitivity),
                      0.05f, 0.95f);
}

static std::array<float, DERIVED_EMOTION_COUNT> derive_emotions(
    face_box &face, float minimum_confidence, float sensitivity)
{
    const float derived_threshold = derived_threshold_for_settings(
        minimum_confidence, sensitivity);
    const float mouth_width = std::abs(face.landmarks[8] - face.landmarks[6]);
    const float mouth_ratio = face.width > 0.0f ? mouth_width / face.width : 0.0f;
    const float smile_geometry = std::clamp((mouth_ratio - 0.24f) / 0.18f, 0.0f, 1.0f);
    if (face.emotion_scores[1] >= minimum_confidence)
        face.emotion_scores[1] = std::clamp(
            face.emotion_scores[1] * 0.80f + smile_geometry * 0.20f, 0.0f, 1.0f);

    std::array<float, DERIVED_EMOTION_COUNT> derived{};
    const float negative = std::max({face.emotion_scores[3], face.emotion_scores[4],
                                     face.emotion_scores[5], face.emotion_scores[6],
                                     face.emotion_scores[7]});
    const float movement = std::clamp(face.motion_score, 0.0f, 1.0f);
    const float stress_evidence = std::max(negative, movement);
    const bool happy_accepted =
        std::max(face.emotion_scores[1], smile_geometry) >= derived_threshold;
    const bool neutral_accepted = face.emotion_scores[0] >= derived_threshold;
    const bool negative_accepted = negative >= derived_threshold;
    const bool excitement_accepted =
        std::max({face.emotion_scores[1], face.emotion_scores[2],
                  smile_geometry, movement}) >= derived_threshold;
    const bool stress_accepted = stress_evidence >= derived_threshold;
    if (happy_accepted)
        derived[0] = std::clamp(face.emotion_scores[1] * 0.45f +
                                    smile_geometry * 0.55f, 0.0f, 1.0f); // positive
    if (negative_accepted)
        derived[1] = negative; // negative
    if (neutral_accepted)
        derived[2] = std::clamp(face.emotion_scores[0] * (1.0f - movement) *
                                    (1.0f - face.emotion_scores[2] * 0.25f),
                                0.0f, 1.0f); // calm
    if (excitement_accepted)
        derived[3] = std::max({face.emotion_scores[2],
                               face.emotion_scores[1] * 0.90f,
                               movement}); // excited
    if (stress_accepted)
        derived[4] = std::clamp(stress_evidence * 0.85f + negative * 0.15f,
                                0.0f, 1.0f); // stressed
    for (float &score : derived)
        score = std::clamp(score * sensitivity, 0.0f, 1.0f);
    return derived;
}

static void detector_loop(vision_filter_data *filter)
{
    std::vector<face_track> tracks;
    cv::Mat previous_gray;
    auto last_emotion_inference = std::chrono::steady_clock::time_point::min();
    double last_min_confidence = -1.0;
    double last_derived_sensitivity = -1.0;

    for (;;) {
        cv::Mat bgr;
        {
            std::unique_lock<std::mutex> lock(filter->detection_mutex);
            filter->detection_cv.wait(lock, [filter] {
                return filter->stopping.load() || filter->pending_ready;
            });
            if (filter->stopping.load())
                return;
            bgr = std::move(filter->pending_bgr);
            filter->pending_ready = false;
        }

        if (bgr.empty())
            continue;
        ++filter->processed_frames;

        cv::Mat current_gray;
        cv::cvtColor(bgr, current_gray, cv::COLOR_BGR2GRAY);

        // Track existing boxes between detector passes with optical flow.
        if (!previous_gray.empty() && !tracks.empty() &&
            previous_gray.size() == current_gray.size()) {
            std::vector<cv::Point2f> previous_points;
            std::vector<size_t> point_track_indices;
            previous_points.reserve(tracks.size() * 5);
            point_track_indices.reserve(tracks.size() * 5);
            for (size_t track_index = 0; track_index < tracks.size(); ++track_index) {
                const face_track &track = tracks[track_index];
                const float left = (track.box.x + track.box.width * 0.25f) * previous_gray.cols;
                const float right = (track.box.x + track.box.width * 0.75f) * previous_gray.cols;
                const float top = (track.box.y + track.box.height * 0.25f) * previous_gray.rows;
                const float bottom = (track.box.y + track.box.height * 0.75f) * previous_gray.rows;
                const float center_x = (left + right) * 0.5f;
                const float center_y = (top + bottom) * 0.5f;
                const cv::Point2f points[] = {
                    {left, top}, {right, top}, {center_x, center_y},
                    {left, bottom}, {right, bottom},
                };
                for (const cv::Point2f &point : points) {
                    previous_points.push_back(point);
                    point_track_indices.push_back(track_index);
                }
            }

            std::vector<cv::Point2f> current_points;
            std::vector<uint8_t> status;
            std::vector<float> errors;
            try {
                cv::calcOpticalFlowPyrLK(previous_gray, current_gray,
                                         previous_points, current_points,
                                         status, errors);
            } catch (const cv::Exception &error) {
                VISION_LOG(LOG_WARNING, "Face tracking optical-flow reset: %s", error.what());
                current_points.clear();
                status.clear();
            }

            std::vector<std::vector<float>> dx_by_track(tracks.size());
            std::vector<std::vector<float>> dy_by_track(tracks.size());
            for (size_t i = 0; i < current_points.size() && i < status.size(); ++i) {
                if (!status[i])
                    continue;
                const size_t track_index = point_track_indices[i];
                const float dx = (current_points[i].x / current_gray.cols) -
                                 (previous_points[i].x / previous_gray.cols);
                const float dy = (current_points[i].y / current_gray.rows) -
                                 (previous_points[i].y / previous_gray.rows);
                dx_by_track[track_index].push_back(dx);
                dy_by_track[track_index].push_back(dy);
            }

            for (size_t track_index = 0; track_index < tracks.size(); ++track_index) {
                if (dx_by_track[track_index].empty())
                    continue;
                auto &dx_values = dx_by_track[track_index];
                auto &dy_values = dy_by_track[track_index];
                std::sort(dx_values.begin(), dx_values.end());
                std::sort(dy_values.begin(), dy_values.end());
                tracks[track_index].box.x += dx_values[dx_values.size() / 2];
                tracks[track_index].box.y += dy_values[dy_values.size() / 2];
                std::vector<float> point_motion;
                point_motion.reserve(dx_values.size());
                for (size_t point = 0; point < dx_values.size(); ++point)
                    point_motion.push_back(std::hypot(dx_values[point], dy_values[point]));
                std::sort(point_motion.begin(), point_motion.end());
                const float flow_translation = point_motion[point_motion.size() / 2];
                const float normalized_motion = std::clamp(
                    flow_translation / std::max(tracks[track_index].box.width, 0.01f) * 40.0f,
                    0.0f, 1.0f);
                tracks[track_index].box.motion_score +=
                    (normalized_motion - tracks[track_index].box.motion_score) * 0.60f;
            }
        }

        // face_interval controls GPU sampling in face_render(); every submitted
        // sample is a detector/tracker step here.
        const bool run_detection = filter->face_detector_ready;

        std::vector<face_box> normalized;
        if (run_detection && filter->face_detector_ready) {
            ++filter->detector_runs;
            cv::Mat detected;
            filter->face_detector->setInputSize(bgr.size());
            filter->face_detector->detect(bgr, detected);
            if (!detected.empty()) {
                ++filter->detection_hits;
                normalized.reserve(std::min(static_cast<size_t>(detected.rows), MAX_FACE_BOXES));
                for (int row = 0; row < detected.rows && normalized.size() < MAX_FACE_BOXES; ++row) {
                    const float x = detected.at<float>(row, 0);
                    const float y = detected.at<float>(row, 1);
                    const float width = detected.at<float>(row, 2);
                    const float height = detected.at<float>(row, 3);
                    const float score = detected.at<float>(row, 14);
                    if (score < 0.35f)
                        continue;
                    const float nx = std::clamp(x / bgr.cols, 0.0f, 1.0f);
                    const float ny = std::clamp(y / bgr.rows, 0.0f, 1.0f);
                    const float nw = std::clamp(width / bgr.cols, 0.0f, 1.0f - nx);
                    const float nh = std::clamp(height / bgr.rows, 0.0f, 1.0f - ny);
                    if (nw <= 0.0f || nh <= 0.0f)
                        continue;
                    if (std::min(nw, nh) < static_cast<float>(filter->face_min_size))
                        continue;
                    const float right_eye_x = detected.at<float>(row, 4);
                    const float right_eye_y = detected.at<float>(row, 5);
                    const float left_eye_x = detected.at<float>(row, 6);
                    const float left_eye_y = detected.at<float>(row, 7);
                    const float nose_x = detected.at<float>(row, 8);
                    const float angle = std::atan2(left_eye_y - right_eye_y,
                                                   left_eye_x - right_eye_x);
                    const float eye_y = std::clamp(
                        ((right_eye_y + left_eye_y) * 0.5f) / bgr.rows, 0.0f, 1.0f);
                    const float normalized_nose_x = std::clamp(
                        nose_x / bgr.cols, 0.0f, 1.0f);
                    face_box box{nx, ny, nw, nh, angle, eye_y, normalized_nose_x};
                    for (size_t landmark = 0; landmark < box.landmarks.size(); ++landmark)
                        box.landmarks[landmark] = std::clamp(
                            detected.at<float>(row, 4 + static_cast<int>(landmark)) /
                                (landmark % 2 == 0 ? bgr.cols : bgr.rows),
                            0.0f, 1.0f);
                    normalized.push_back(box);
                    ++filter->accepted_detections;
                }
            }
        }

        const auto now = std::chrono::steady_clock::now();
        if (last_min_confidence != filter->emotion_min_confidence ||
            last_derived_sensitivity != filter->derived_emotion_sensitivity) {
            for (face_track &track : tracks) {
                track.box.emotion_displayed = -1;
                track.box.emotion_displayed_until = {};
                track.box.emotion_queue.clear();
                track.box.emotion_candidate = -1;
                track.box.emotion_candidate_since = {};
            }
            last_min_confidence = filter->emotion_min_confidence;
            last_derived_sensitivity = filter->derived_emotion_sensitivity;
        }
        std::vector<face_box> tracked;
        if (run_detection) {
            tracked = update_tracks(
                tracks, normalized,
                static_cast<float>(filter->tracking_smoothing),
                static_cast<float>(filter->tracking_iou),
                filter->tracking_hold,
                now);
            const bool present = !normalized.empty();
            filter->current_detection_present.store(present);
            filter->last_detection_ns.store(
                present ? static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count()) : 0);
        } else {
            filter->current_detection_present.store(false);
            filter->last_detection_ns.store(0);
            tracked.reserve(std::min(tracks.size(), MAX_FACE_BOXES));
            for (const face_track &track : tracks) {
                if (tracked.size() == MAX_FACE_BOXES)
                    break;
                tracked.push_back(track.box);
            }
        }

        const bool run_emotion = (filter->emotion_overlay || filter->emotion_panel) &&
            filter->emotion_net_ready &&
            !tracked.empty() &&
            (last_emotion_inference == std::chrono::steady_clock::time_point::min() ||
             now - last_emotion_inference >= std::chrono::milliseconds(
                 std::max(200, filter->emotion_interval_ms)));
        if (run_emotion) {
            last_emotion_inference = now;
            std::vector<size_t> ranked(tracked.size());
            std::iota(ranked.begin(), ranked.end(), 0);
            std::sort(ranked.begin(), ranked.end(), [&tracked](size_t a, size_t b) {
                return tracked[a].width * tracked[a].height >
                       tracked[b].width * tracked[b].height;
            });
            for (size_t i = 0; i < std::min<size_t>(10, ranked.size()); ++i) {
                tracked[ranked[i]].emotion_scores =
                    infer_emotion(filter, bgr, tracked[ranked[i]]);
                const auto derived = derive_emotions(
                    tracked[ranked[i]], static_cast<float>(filter->emotion_min_confidence),
                    static_cast<float>(filter->derived_emotion_sensitivity));
                tracked[ranked[i]].derived_emotion_scores = derived;
                const int accepted_emotion = dominant_emotion(
                    tracked[ranked[i]],
                    static_cast<float>(filter->emotion_min_confidence));
                int displayed_candidate = accepted_emotion;
                const auto best_derived = std::max_element(derived.begin(), derived.end());
                const float derived_threshold = derived_threshold_for_settings(
                    static_cast<float>(filter->emotion_min_confidence),
                    static_cast<float>(filter->derived_emotion_sensitivity));
                if (best_derived != derived.end() &&
                    *best_derived >= derived_threshold)
                    displayed_candidate = RAW_EMOTION_COUNT + static_cast<int>(
                        std::distance(derived.begin(), best_derived));
                const bool queued_for_display = update_emotion_state(
                    tracked[ranked[i]], displayed_candidate, now);
                if (queued_for_display && accepted_emotion >= 0) {
                    if (displayed_candidate >= static_cast<int>(RAW_EMOTION_COUNT)) {
                        const size_t derived_index = static_cast<size_t>(displayed_candidate) -
                                                     RAW_EMOTION_COUNT;
                        const size_t matrix_case = derived_index * RAW_EMOTION_COUNT +
                                                   static_cast<size_t>(accepted_emotion);
                        filter->emotion_panel_counters[matrix_case]
                            .fetch_add(1, std::memory_order_relaxed);
                    } else {
                        filter->raw_emotion_panel_counters[static_cast<size_t>(accepted_emotion)]
                            .fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        }
        for (face_box &tracked_face : tracked) {
            advance_emotion_queue(tracked_face, now);
            size_t best_track = tracks.size();
            float best_iou = 0.0f;
            for (size_t track_index = 0; track_index < tracks.size(); ++track_index) {
                const float overlap = box_iou(tracks[track_index].box, tracked_face);
                if (overlap > best_iou) {
                    best_iou = overlap;
                    best_track = track_index;
                }
            }
            if (best_track == tracks.size())
                continue;
            tracks[best_track].box.emotion_scores = tracked_face.emotion_scores;
            tracks[best_track].box.derived_emotion_scores = tracked_face.derived_emotion_scores;
            tracks[best_track].box.emotion_displayed = tracked_face.emotion_displayed;
            tracks[best_track].box.emotion_displayed_until = tracked_face.emotion_displayed_until;
            tracks[best_track].box.emotion_queue = tracked_face.emotion_queue;
            tracks[best_track].box.emotion_candidate = tracked_face.emotion_candidate;
            tracks[best_track].box.emotion_candidate_since = tracked_face.emotion_candidate_since;
        }

        previous_gray = std::move(current_gray);
        std::lock_guard<std::mutex> lock(filter->detection_mutex);
        filter->latest_faces = std::move(tracked);
    }
}

static void set_color(gs_eparam_t *param, uint32_t packed)
{
    const float a = static_cast<float>((packed >> 24) & 0xFF) / 255.0f;
    const float r = static_cast<float>((packed >> 16) & 0xFF) / 255.0f;
    const float g = static_cast<float>((packed >> 8) & 0xFF) / 255.0f;
    const float b = static_cast<float>(packed & 0xFF) / 255.0f;
    struct vec4 color = {r, g, b, a};
    gs_effect_set_vec4(param, &color);
}

static bool detection_is_alive(const vision_filter_data *filter)
{
    if (!filter->current_detection_present.load())
        return false;
    const uint64_t last = filter->last_detection_ns.load();
    if (last == 0)
        return false;
    const uint64_t now = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count());
    return now >= last && now - last <= 300000000ULL;
}

static size_t configured_overlay_rank(const vision_filter_data *filter, int overlay_id)
{
    for (size_t rank = 0; rank < filter->overlay_slots.size(); ++rank) {
        if (filter->overlay_slots[rank] == overlay_id)
            return rank;
    }
    return MAX_FACE_BOXES;
}

static bool target_is_visible(const face_box &locked_box,
                              const std::vector<face_box> &faces)
{
    for (const face_box &face : faces) {
        if (box_iou(locked_box, face) >= 0.05f)
            return true;
        const float locked_center_x = locked_box.x + locked_box.width * 0.5f;
        const float locked_center_y = locked_box.y + locked_box.height * 0.5f;
        const float face_center_x = face.x + face.width * 0.5f;
        const float face_center_y = face.y + face.height * 0.5f;
        const float distance = std::hypot(locked_center_x - face_center_x,
                                         locked_center_y - face_center_y);
        if (distance <= std::max(locked_box.width, locked_box.height) * 0.75f)
            return true;
    }
    return false;
}

static bool update_sunglasses_target(vision_filter_data *filter,
                                     const std::vector<face_box> &faces,
                                     size_t rank, face_box &target)
{
    if (!filter->sunglasses_overlay || !detection_is_alive(filter) ||
        faces.size() <= rank) {
        filter->sunglasses_candidate_valid = false;
        filter->sunglasses_locked = false;
        return false;
    }
    if (filter->sunglasses_locked &&
        !target_is_visible(filter->sunglasses_locked_box, faces)) {
        filter->sunglasses_candidate_valid = false;
        filter->sunglasses_locked = false;
        return false;
    }

    std::vector<face_box> sorted_faces = faces;
    std::sort(sorted_faces.begin(), sorted_faces.end(), [](const face_box &a, const face_box &b) {
            return a.width * a.height < b.width * b.height;
    });
    const face_box biggest = sorted_faces[sorted_faces.size() - 1 - rank];
    const auto now = std::chrono::steady_clock::now();
    constexpr float target_iou = 0.25f;
    constexpr auto lock_delay = std::chrono::milliseconds(80);
    constexpr auto maximum_display_time = std::chrono::seconds(30);

    if (filter->sunglasses_locked &&
        now >= filter->sunglasses_display_until) {
        filter->sunglasses_locked = false;
        filter->sunglasses_candidate_valid = false;
    }

    if (!filter->sunglasses_locked) {
        if (!filter->sunglasses_candidate_valid ||
            box_iou(filter->sunglasses_candidate, biggest) < target_iou) {
            filter->sunglasses_candidate = biggest;
            filter->sunglasses_candidate_since = now;
            filter->sunglasses_candidate_valid = true;
        } else {
            filter->sunglasses_candidate = biggest;
        }

        if (now - filter->sunglasses_candidate_since >= lock_delay) {
            filter->sunglasses_locked = true;
            filter->sunglasses_locked_box = biggest;
            filter->sunglasses_display_until = now + maximum_display_time;
            VISION_LOG(LOG_INFO, "Face sunglasses target locked after 80 ms");
        }
    } else if (box_iou(filter->sunglasses_locked_box, biggest) >= target_iou) {
        filter->sunglasses_locked_box = biggest;
        filter->sunglasses_candidate_valid = false;
    } else {
        if (!filter->sunglasses_candidate_valid ||
            box_iou(filter->sunglasses_candidate, biggest) < target_iou) {
            filter->sunglasses_candidate = biggest;
            filter->sunglasses_candidate_since = now;
            filter->sunglasses_candidate_valid = true;
        } else {
            filter->sunglasses_candidate = biggest;
        }

        if (now - filter->sunglasses_candidate_since >= lock_delay) {
            filter->sunglasses_locked_box = biggest;
            filter->sunglasses_display_until = now + maximum_display_time;
            filter->sunglasses_candidate_valid = false;
            VISION_LOG(LOG_INFO, "Face sunglasses target switched after 80 ms");
        }
    }

    if (!filter->sunglasses_locked)
        return false;
    target = filter->sunglasses_locked_box;
    return true;
}

static bool update_pirate_hat_target(vision_filter_data *filter,
                                     const std::vector<face_box> &faces,
                                     size_t rank, face_box &target)
{
    if (!filter->pirate_hat_overlay || !detection_is_alive(filter) ||
        faces.size() <= rank) {
        filter->pirate_hat_candidate_valid = false;
        filter->pirate_hat_locked = false;
        return false;
    }

    if (filter->pirate_hat_locked &&
        !target_is_visible(filter->pirate_hat_locked_box, faces)) {
        filter->pirate_hat_candidate_valid = false;
        filter->pirate_hat_locked = false;
        return false;
    }

    std::vector<face_box> sorted_faces = faces;
    std::sort(sorted_faces.begin(), sorted_faces.end(), [](const face_box &a, const face_box &b) {
        return a.width * a.height > b.width * b.height;
    });
    const face_box second_face = sorted_faces[rank];
    const auto now = std::chrono::steady_clock::now();
    constexpr float target_iou = 0.25f;
    constexpr auto lock_delay = std::chrono::milliseconds(80);
    constexpr auto maximum_display_time = std::chrono::seconds(30);

    if (filter->pirate_hat_locked &&
        now >= filter->pirate_hat_display_until) {
        filter->pirate_hat_locked = false;
        filter->pirate_hat_candidate_valid = false;
    }

    if (!filter->pirate_hat_locked) {
        if (!filter->pirate_hat_candidate_valid ||
            box_iou(filter->pirate_hat_candidate, second_face) < target_iou) {
            filter->pirate_hat_candidate = second_face;
            filter->pirate_hat_candidate_since = now;
            filter->pirate_hat_candidate_valid = true;
        } else {
            filter->pirate_hat_candidate = second_face;
        }
        if (now - filter->pirate_hat_candidate_since >= lock_delay) {
            filter->pirate_hat_locked = true;
            filter->pirate_hat_locked_box = second_face;
            filter->pirate_hat_display_until = now + maximum_display_time;
            VISION_LOG(LOG_INFO, "Face pirate hat target locked after 80 ms");
        }
    } else if (box_iou(filter->pirate_hat_locked_box, second_face) >= target_iou) {
        filter->pirate_hat_locked_box = second_face;
        filter->pirate_hat_candidate_valid = false;
    } else {
        if (!filter->pirate_hat_candidate_valid ||
            box_iou(filter->pirate_hat_candidate, second_face) < target_iou) {
            filter->pirate_hat_candidate = second_face;
            filter->pirate_hat_candidate_since = now;
            filter->pirate_hat_candidate_valid = true;
        } else {
            filter->pirate_hat_candidate = second_face;
        }
        if (now - filter->pirate_hat_candidate_since >= lock_delay) {
            filter->pirate_hat_locked_box = second_face;
            filter->pirate_hat_display_until = now + maximum_display_time;
            filter->pirate_hat_candidate_valid = false;
            VISION_LOG(LOG_INFO, "Face pirate hat target switched after 80 ms");
        }
    }

    if (!filter->pirate_hat_locked)
        return false;
    target = filter->pirate_hat_locked_box;
    return true;
}

static bool update_clown_mask_target(vision_filter_data *filter,
                                     const std::vector<face_box> &faces,
                                     size_t rank, face_box &target)
{
    if ((!filter->clown_mask_overlay && !filter->darth_vader_overlay &&
         !filter->mustache_overlay) || !detection_is_alive(filter) ||
        faces.size() <= rank) {
        filter->clown_mask_candidate_valid = false;
        filter->clown_mask_locked = false;
        return false;
    }

    if (filter->clown_mask_locked &&
        !target_is_visible(filter->clown_mask_locked_box, faces)) {
        filter->clown_mask_candidate_valid = false;
        filter->clown_mask_locked = false;
        return false;
    }

    std::vector<face_box> sorted_faces = faces;
    std::sort(sorted_faces.begin(), sorted_faces.end(), [](const face_box &a, const face_box &b) {
        return a.width * a.height > b.width * b.height;
    });
    const face_box third_face = sorted_faces[rank];
    const auto now = std::chrono::steady_clock::now();
    constexpr float target_iou = 0.25f;
    constexpr auto lock_delay = std::chrono::milliseconds(80);
    constexpr auto maximum_display_time = std::chrono::seconds(30);

    if (filter->clown_mask_locked &&
        now >= filter->clown_mask_display_until) {
        filter->clown_mask_locked = false;
        filter->clown_mask_candidate_valid = false;
    }

    if (!filter->clown_mask_locked) {
        if (!filter->clown_mask_candidate_valid ||
            box_iou(filter->clown_mask_candidate, third_face) < target_iou) {
            filter->clown_mask_candidate = third_face;
            filter->clown_mask_candidate_since = now;
            filter->clown_mask_candidate_valid = true;
        } else {
            filter->clown_mask_candidate = third_face;
        }
        if (now - filter->clown_mask_candidate_since >= lock_delay) {
            filter->clown_mask_locked = true;
            filter->clown_mask_locked_box = third_face;
            filter->clown_mask_display_until = now + maximum_display_time;
            VISION_LOG(LOG_INFO, "Face clown mask target locked after 80 ms");
        }
    } else if (box_iou(filter->clown_mask_locked_box, third_face) >= target_iou) {
        filter->clown_mask_locked_box = third_face;
        filter->clown_mask_candidate_valid = false;
    } else {
        if (!filter->clown_mask_candidate_valid ||
            box_iou(filter->clown_mask_candidate, third_face) < target_iou) {
            filter->clown_mask_candidate = third_face;
            filter->clown_mask_candidate_since = now;
            filter->clown_mask_candidate_valid = true;
        } else {
            filter->clown_mask_candidate = third_face;
        }
        if (now - filter->clown_mask_candidate_since >= lock_delay) {
            filter->clown_mask_locked_box = third_face;
            filter->clown_mask_display_until = now + maximum_display_time;
            filter->clown_mask_candidate_valid = false;
            VISION_LOG(LOG_INFO, "Face clown mask target switched after 80 ms");
        }
    }

    if (!filter->clown_mask_locked)
        return false;
    target = filter->clown_mask_locked_box;
    return true;
}

static std::string emotion_param_name(const char *prefix, size_t index)
{
    const std::string suffix = index < 10
        ? std::to_string(index)
        : "_" + std::to_string(index);
    return std::string(prefix) + suffix;
}

static size_t representative_emotion_icon(size_t matrix_case)
{
    static constexpr std::array<size_t, MATRIX_CASE_COUNT> representatives = {
        0, 1, 2, 0, 1, 1, 0, 1,
        3, 7, 6, 3, 4, 5, 6, 7,
        0, 1, 0, 0, 0, 0, 0, 0,
        1, 2, 2, 3, 4, 2, 6, 7,
        6, 7, 6, 4, 4, 5, 6, 4,
    };
    return representatives[matrix_case];
}

static void render_faces(vision_filter_data *filter, uint32_t source_width,
                         uint32_t source_height)
{
    std::vector<face_box> faces;
    {
        std::lock_guard<std::mutex> lock(filter->detection_mutex);
        faces = filter->latest_faces;
    }

    gs_effect_set_int(filter->face_count_param,
                      filter->face_detection && filter->show_face_boxes
                          ? static_cast<int>(faces.size()) : 0);
    struct vec4 sunglasses_box = {0.0f, 0.0f, 0.0f, 0.0f};
    face_box target{};
    const size_t sunglasses_rank = configured_overlay_rank(filter, 1);
    if (filter->face_detection && filter->sunglasses_image_ready &&
        sunglasses_rank < MAX_FACE_BOXES &&
        update_sunglasses_target(filter, faces, sunglasses_rank, target)) {
        const float image_aspect = filter->sunglasses_image.cy > 0
            ? static_cast<float>(filter->sunglasses_image.cx) /
              static_cast<float>(filter->sunglasses_image.cy)
            : 1.0f;
        const float overlay_width = target.width *
            static_cast<float>(filter->sunglasses_size_ratio);
        const float overlay_height = overlay_width *
            (static_cast<float>(source_width) / static_cast<float>(source_height)) /
            image_aspect;
        const float eye_y = filter->flip_analysis_vertical
            ? 1.0f - target.eye_y
            : target.eye_y;
        sunglasses_box = {
            target.nose_x - overlay_width * 0.5f,
            eye_y - overlay_height * 0.5f,
            overlay_width,
            overlay_height,
        };
    }
    gs_effect_set_vec4(filter->sunglasses_box_param, &sunglasses_box);
    // YuNet eye landmarks provide the live face inclination. The shader
    // performs inverse sampling internally, so pass the detected eye-line
    // angle directly here.
    gs_effect_set_float(filter->sunglasses_angle_param, target.angle);
    gs_effect_set_texture(filter->sunglasses_image_param,
                          filter->sunglasses_image.texture);

    struct vec4 pirate_hat_box = {0.0f, 0.0f, 0.0f, 0.0f};
    float pirate_hat_angle = 0.0f;
    face_box hat_target{};
    const size_t pirate_hat_rank = configured_overlay_rank(filter, 2);
    if (filter->face_detection && filter->pirate_hat_image_ready &&
        pirate_hat_rank < MAX_FACE_BOXES &&
        update_pirate_hat_target(filter, faces, pirate_hat_rank, hat_target)) {
        const face_box &target = hat_target;
        const float image_aspect = filter->pirate_hat_image.cy > 0
            ? static_cast<float>(filter->pirate_hat_image.cx) /
              static_cast<float>(filter->pirate_hat_image.cy)
            : 1.0f;
        const float hat_width = target.width *
            static_cast<float>(filter->pirate_hat_size_ratio);
        const float hat_height = hat_width *
            (static_cast<float>(source_width) / static_cast<float>(source_height)) /
            image_aspect;
        const float target_y = filter->flip_analysis_vertical
            ? 1.0f - (target.y + target.height)
            : target.y;
        pirate_hat_box = {
            target.x - (hat_width - target.width) * 0.5f,
            target_y - hat_height * 0.58f,
            hat_width,
            hat_height,
        };
        pirate_hat_angle = target.angle;
    }
    gs_effect_set_vec4(filter->pirate_hat_box_param, &pirate_hat_box);
    gs_effect_set_float(filter->pirate_hat_angle_param, pirate_hat_angle);
    gs_effect_set_texture(filter->pirate_hat_image_param,
                          filter->pirate_hat_image.texture);

    struct vec4 clown_mask_box = {0.0f, 0.0f, 0.0f, 0.0f};
    float clown_mask_angle = 0.0f;
    face_box mask_target{};
    const size_t clown_mask_rank = configured_overlay_rank(filter, 3);
    const size_t darth_vader_rank = configured_overlay_rank(filter, 4);
    const size_t mustache_rank = configured_overlay_rank(filter, 5);
    const bool use_mustache = filter->mustache_overlay &&
        filter->mustache_image_ready && mustache_rank < MAX_FACE_BOXES &&
        (clown_mask_rank >= MAX_FACE_BOXES || mustache_rank < clown_mask_rank) &&
        (darth_vader_rank >= MAX_FACE_BOXES || mustache_rank < darth_vader_rank);
    const bool use_darth_vader = filter->darth_vader_overlay &&
        filter->darth_vader_image_ready && darth_vader_rank < MAX_FACE_BOXES &&
        (clown_mask_rank >= MAX_FACE_BOXES || darth_vader_rank < clown_mask_rank) &&
        (!use_mustache || darth_vader_rank < mustache_rank);
    const size_t mask_rank = use_mustache ? mustache_rank
        : (use_darth_vader ? darth_vader_rank : clown_mask_rank);
    const gs_image_file_ex_t &mask_image = use_mustache
        ? filter->mustache_image
        : (use_darth_vader ? filter->darth_vader_image : filter->clown_mask_image);
    if (filter->face_detection && mask_image.loaded && mask_image.texture &&
        mask_rank < MAX_FACE_BOXES &&
        update_clown_mask_target(filter, faces, mask_rank, mask_target)) {
        const float image_aspect = mask_image.cy > 0
            ? static_cast<float>(mask_image.cx) /
              static_cast<float>(mask_image.cy)
            : 1.0f;
        const float mask_width = mask_target.width * static_cast<float>(
            use_mustache ? filter->mustache_size_ratio
            : (use_darth_vader ? filter->darth_vader_size_ratio
                               : filter->clown_mask_size_ratio));
        const float mask_height = mask_width *
            (static_cast<float>(source_width) / static_cast<float>(source_height)) /
            image_aspect;
        const float target_y = filter->flip_analysis_vertical
            ? 1.0f - (mask_target.y + mask_target.height)
            : mask_target.y;
        const float center_x = mask_target.nose_x;
        const float mouth_y = filter->flip_analysis_vertical
            ? 1.0f - (mask_target.landmarks[7] + mask_target.landmarks[9]) * 0.5f
            : (mask_target.landmarks[7] + mask_target.landmarks[9]) * 0.5f;
        // Keep the mustache horizontally centered on the nose, while placing
        // its visible hair just above the mouth line.
        const float center_y = use_mustache
            ? mouth_y - mask_height * 0.20f
            : target_y + mask_target.height *
                  (use_darth_vader ? 0.50f : 0.58f);
        clown_mask_box = {
            center_x - mask_width * 0.5f,
            center_y - mask_height * 0.5f,
            mask_width,
            mask_height,
        };
        // The cyan debug axis is perpendicular to the eye line. The mustache
        // must be perpendicular to that axis, so its Z rotation returns to the
        // eye-line direction.
        constexpr float half_pi = 1.57079632679f;
        const float blue_axis_angle = mask_target.angle + half_pi;
        clown_mask_angle = use_mustache
            ? blue_axis_angle - half_pi
            : -mask_target.angle;
    }
    gs_effect_set_vec4(filter->clown_mask_box_param, &clown_mask_box);
    gs_effect_set_float(filter->clown_mask_angle_param, clown_mask_angle);
    gs_effect_set_texture(filter->clown_mask_image_param,
                          use_mustache ? filter->mustache_image.texture
                          : (use_darth_vader ? filter->darth_vader_image.texture
                                             : filter->clown_mask_image.texture));

    gs_effect_set_texture(filter->emotion_image_param, filter->emotion_image.texture);
    gs_effect_set_float(filter->emotion_alpha_param,
                        static_cast<float>(filter->emotion_alpha));
    std::array<float, PANEL_EMOTION_COUNT> panel_scores{};
    std::array<float, PANEL_EMOTION_COUNT> panel_icons{};
    std::array<uint64_t, RAW_EMOTION_COUNT> representative_counts{};
    for (size_t raw = 0; raw < RAW_EMOTION_COUNT; ++raw)
        representative_counts[raw] = filter->raw_emotion_panel_counters[raw].load(
            std::memory_order_relaxed);
    double panel_weight_total = 0.0;
    for (size_t matrix_case = 0; matrix_case < MATRIX_CASE_COUNT; ++matrix_case) {
        const uint64_t count = filter->emotion_panel_counters[matrix_case].load(
            std::memory_order_relaxed);
        representative_counts[representative_emotion_icon(matrix_case)] += count;
    }
    for (const uint64_t count : representative_counts) {
        if (count > 0)
            panel_weight_total += std::log1p(static_cast<double>(count));
    }
    std::vector<size_t> representative_ranks(RAW_EMOTION_COUNT);
    std::iota(representative_ranks.begin(), representative_ranks.end(), 0);
    std::sort(representative_ranks.begin(), representative_ranks.end(),
              [&representative_counts](size_t a, size_t b) {
                  return representative_counts[a] > representative_counts[b];
              });
    size_t panel_count = 0;
    if (filter->emotion_panel && panel_weight_total > 0.0) {
        for (size_t rank = 0; rank < representative_ranks.size() &&
             panel_count < panel_scores.size(); ++rank) {
            const size_t icon = representative_ranks[rank];
            if (representative_counts[icon] == 0)
                break;
            const double weight = std::log1p(static_cast<double>(representative_counts[icon]));
            panel_scores[panel_count] = static_cast<float>(weight / panel_weight_total);
            panel_icons[panel_count] = static_cast<float>(icon);
            ++panel_count;
        }
    }
    for (size_t emotion = 0; emotion < panel_scores.size(); ++emotion) {
        gs_effect_set_float(filter->emotion_panel_score_params[emotion], panel_scores[emotion]);
        gs_effect_set_float(filter->emotion_panel_icon_params[emotion], panel_icons[emotion]);
    }
    gs_effect_set_int(filter->emotion_panel_count_param, static_cast<int>(panel_count));
    gs_effect_set_int(filter->emotion_panel_corner_param, filter->emotion_panel_corner);
    gs_effect_set_float(filter->emotion_panel_margin_x_param,
                        static_cast<float>(filter->emotion_panel_margin_x));
    gs_effect_set_float(filter->emotion_panel_margin_y_param,
                        static_cast<float>(filter->emotion_panel_margin_y));
    gs_effect_set_float(filter->emotion_panel_alpha_param,
                        static_cast<float>(filter->emotion_panel_alpha));
    std::vector<size_t> emotion_ranks(faces.size());
    std::iota(emotion_ranks.begin(), emotion_ranks.end(), 0);
    std::sort(emotion_ranks.begin(), emotion_ranks.end(), [&faces](size_t a, size_t b) {
        return faces[a].width * faces[a].height > faces[b].width * faces[b].height;
    });
    for (size_t slot = 0; slot < MAX_FACE_BOXES; ++slot) {
        struct vec4 box = {0.0f, 0.0f, 0.0f, 0.0f};
        struct vec4 atlas_rect = {0.0f, 0.0f, 0.0f, 0.0f};
        if (filter->emotion_overlay && filter->emotion_image_ready &&
            detection_is_alive(filter) && slot < emotion_ranks.size()) {
            const face_box &face = faces[emotion_ranks[slot]];
            const int emotion = face.emotion_displayed;
            if (emotion >= 0) {
                const float emoji_width = face.width * static_cast<float>(filter->emotion_size_ratio);
                const float emoji_height = emoji_width *
                    (static_cast<float>(source_width) / static_cast<float>(source_height));
                const float center_x = face.x + face.width * 0.5f;
                const float y = std::max(0.0f, face.y - emoji_height - face.height * 0.04f);
                box = {center_x - emoji_width * 0.5f, y, emoji_width, emoji_height};
                size_t atlas_index = static_cast<size_t>(emotion);
                if (emotion >= static_cast<int>(RAW_EMOTION_COUNT)) {
                    const int raw_emotion = dominant_emotion(
                        face, static_cast<float>(filter->emotion_min_confidence));
                    const size_t raw_index = raw_emotion >= 0
                        ? static_cast<size_t>(raw_emotion) : 0;
                    atlas_index = EMOTION_MATRIX_OFFSET +
                        (static_cast<size_t>(emotion) - RAW_EMOTION_COUNT) * RAW_EMOTION_COUNT +
                        raw_index;
                }
                atlas_rect = {static_cast<float>(atlas_index) /
                                  static_cast<float>(EMOTION_ATLAS_COUNT), 0.0f,
                              1.0f / static_cast<float>(EMOTION_ATLAS_COUNT), 1.0f};
            }
        }
        if (filter->emotion_box_params[slot])
            gs_effect_set_vec4(filter->emotion_box_params[slot], &box);
        if (filter->emotion_uv_params[slot])
            gs_effect_set_vec4(filter->emotion_uv_params[slot], &atlas_rect);
    }

    for (size_t i = 0; i < MAX_FACE_BOXES; ++i) {
        struct vec4 box = {0.0f, 0.0f, 0.0f, 0.0f};
        if (i < faces.size()) {
            const face_box &face = faces[i];
            box = {face.x, filter->flip_analysis_vertical
                                  ? 1.0f - (face.y + face.height)
                                  : face.y,
                   face.width, face.height};
        }
        gs_effect_set_vec4(filter->face_box_params[i], &box);
        for (size_t landmark = 0; landmark < 3; ++landmark) {
            struct vec4 points = {-1.0f, -1.0f, -1.0f, -1.0f};
            for (size_t point_index = 0; point_index < 2; ++point_index) {
                const size_t source_index = landmark * 4 + point_index * 2;
                if (i < faces.size() && source_index + 1 < faces[i].landmarks.size()) {
                    if (point_index == 0) {
                        points.x = faces[i].landmarks[source_index];
                        points.y = faces[i].landmarks[source_index + 1];
                    } else {
                        points.z = faces[i].landmarks[source_index];
                        points.w = faces[i].landmarks[source_index + 1];
                    }
                    if (filter->flip_analysis_vertical) {
                        if (point_index == 0)
                            points.y = 1.0f - points.y;
                        else
                            points.w = 1.0f - points.w;
                    }
                }
            }
            gs_effect_set_vec4(filter->landmark_params[i][landmark], &points);
        }

    }
    set_color(filter->face_box_color_param, filter->face_box_color);
    gs_effect_set_float(filter->face_box_width_param,
                        static_cast<float>(filter->face_box_width));
}

static void contour_render(void *data, gs_effect_t *)
{
    auto *filter = static_cast<vision_filter_data *>(data);
    obs_source_t *parent = obs_filter_get_parent(filter->source);
    if (!parent || !obs_source_process_filter_begin_with_color_space(
                         filter->source, GS_RGBA, GS_CS_SRGB,
                         OBS_ALLOW_DIRECT_RENDERING))
        return;

    const uint32_t width = obs_source_get_base_width(parent);
    const uint32_t height = obs_source_get_base_height(parent);
    if (width == 0 || height == 0 || !filter->effect) {
        obs_source_process_filter_end(filter->source, filter->effect, 0, 0);
        return;
    }

    struct vec2 texel_size = {1.0f / width, 1.0f / height};
    gs_effect_set_float(filter->threshold_param, static_cast<float>(filter->threshold));
    gs_effect_set_float(filter->strength_param, static_cast<float>(filter->strength));
    gs_effect_set_float(filter->color_levels_param, static_cast<float>(filter->color_levels));
    gs_effect_set_float(filter->saturation_param, static_cast<float>(filter->saturation));
    gs_effect_set_float(filter->fill_strength_param, static_cast<float>(filter->fill_strength));
    gs_effect_set_float(filter->comic_strength_param, static_cast<float>(filter->comic_strength));
    gs_effect_set_vec2(filter->texel_size_param, &texel_size);
    set_color(filter->outline_color_param, filter->color);
    set_color(filter->fill_color_param, filter->fill_color);
    obs_source_process_filter_end(filter->source, filter->effect, 0, 0);
}

static void submit_detection_bgr(vision_filter_data *filter, cv::Mat bgr);

static void refresh_capture_window(vision_filter_data *filter, obs_source_t *parent)
{
    obs_data_t *settings = obs_source_get_settings(parent);
    if (!settings)
        return;
    const char *value = obs_data_get_string(settings, "capture_window");
    std::string raw = value ? value : "";
    for (char &ch : raw) {
        if (ch == '\r' || ch == '\n')
            ch = '|';
    }
    uint64_t window_id = 0;
    if (value && *value)
        window_id = std::strtoull(value, nullptr, 10);
    const int cut_top = static_cast<int>(obs_data_get_int(settings, "cut_top"));
    const int cut_left = static_cast<int>(obs_data_get_int(settings, "cut_left"));
    const int cut_right = static_cast<int>(obs_data_get_int(settings, "cut_right"));
    const int source_height = static_cast<int>(obs_source_get_base_height(parent));
    filter->crop_top.store(std::max(0, cut_top));
    filter->crop_left.store(std::max(0, cut_left));
    filter->crop_right.store(std::max(0, cut_right));
    filter->crop_height.store(std::max(0, source_height));
    obs_data_release(settings);
    const uint64_t previous = filter->capture_window_id.exchange(window_id);
    {
        std::lock_guard<std::mutex> lock(filter->capture_selection_mutex);
        filter->capture_selection = value ? value : "";
    }
    if (window_id != previous || previous == 0) {
        VISION_LOG(LOG_INFO, "Face capture_window raw='%s' parsed_decimal=%llu parsed_hex=0x%llx",
             raw.c_str(), static_cast<unsigned long long>(window_id),
             static_cast<unsigned long long>(window_id));
    }
    if (window_id != previous)
        VISION_LOG(LOG_INFO, "Face XComposite capture window changed from %llu to %llu",
             static_cast<unsigned long long>(previous),
             static_cast<unsigned long long>(window_id));
}

static void x11_capture_loop(vision_filter_data *filter)
{
    x11_capture_session capture;
    while (!filter->stopping.load()) {
        std::string selection;
        {
            std::lock_guard<std::mutex> lock(filter->capture_selection_mutex);
            selection = filter->capture_selection;
        }
        if (!selection.empty()) {
            ++filter->capture_attempts;
            cv::Mat bgr;
            if (capture.capture(selection, bgr)) {
                ++filter->capture_successes;
                if (filter->capture_successes == 1 || filter->capture_successes % 30 == 0)
                    VISION_LOG(LOG_INFO, "Face XComposite capture success resolved_window=0x%llx frame=%llu size=%dx%d path=%s attempts=%llu failures=%llu",
                         static_cast<unsigned long long>(capture.resolved_window_id()),
                         static_cast<unsigned long long>(filter->capture_successes),
                         bgr.cols, bgr.rows,
                         capture.used_direct_window_fallback() ? "direct-window-fallback" : "composite-pixmap",
                         static_cast<unsigned long long>(filter->capture_attempts),
                         static_cast<unsigned long long>(filter->capture_failures));
                const int top = filter->crop_top.load();
                const int left = filter->crop_left.load();
                const int right = filter->crop_right.load();
                const int requested_height = filter->crop_height.load();
                const int crop_width = bgr.cols - left - right;
                const int crop_height = requested_height > 0
                    ? std::min(requested_height, bgr.rows - top)
                    : bgr.rows - top;
                if (left >= 0 && top >= 0 && crop_width > 0 && crop_height > 0 &&
                    (left != 0 || top != 0 || right != 0 || crop_height != bgr.rows)) {
                    if (!filter->crop_logged) {
                        VISION_LOG(LOG_INFO, "Face source crop full=%dx%d rect=%d,%d %dx%d",
                             bgr.cols, bgr.rows, left, top, crop_width, crop_height);
                        filter->crop_logged = true;
                    }
                    bgr = bgr(cv::Rect(left, top, crop_width, crop_height)).clone();
                }
                const uint32_t width = std::max(160u,
                    static_cast<uint32_t>(bgr.cols * filter->face_scale));
                const uint32_t height = std::max(90u,
                    static_cast<uint32_t>(bgr.rows * filter->face_scale));
                if (width != static_cast<uint32_t>(bgr.cols) ||
                    height != static_cast<uint32_t>(bgr.rows))
                    cv::resize(bgr, bgr, cv::Size(width, height), 0.0, 0.0, cv::INTER_AREA);
                submit_detection_bgr(filter, std::move(bgr));
            } else {
                ++filter->capture_failures;
                if (filter->capture_failures == 1 || filter->capture_failures % 30 == 0)
                    VISION_LOG(LOG_WARNING, "Face XComposite capture failed requested_window=%llu attempts=%llu successes=%llu failures=%llu reason='%s'",
                         static_cast<unsigned long long>(filter->capture_window_id.load()),
                         static_cast<unsigned long long>(filter->capture_attempts),
                         static_cast<unsigned long long>(filter->capture_successes),
                         static_cast<unsigned long long>(filter->capture_failures),
                         capture.last_error().c_str());
            }
        }
        const int interval = std::max(1, filter->face_interval);
        std::this_thread::sleep_for(std::chrono::milliseconds(33 * interval));
    }
}

static void submit_detection_bgr(vision_filter_data *filter, cv::Mat bgr)
{
    if (bgr.empty())
        return;

    if (!filter->first_frame_logged) {
        VISION_LOG(LOG_INFO, "Face detection received dynamic XComposite %ux%u BGR frames",
             bgr.cols, bgr.rows);
        filter->first_frame_logged = true;
    }

    filter->submitted_frames.fetch_add(1);
    {
        std::lock_guard<std::mutex> lock(filter->detection_mutex);
        filter->pending_bgr = std::move(bgr);
        filter->pending_ready = true;
    }
    filter->detection_cv.notify_one();
}


static void log_source_chain_once(vision_filter_data *filter, obs_source_t *parent)
{
    if (filter->source_chain_logged || !parent)
        return;
    filter->source_chain_logged = true;
    VISION_LOG(LOG_INFO, "Face debug parent source='%s' id='%s' base=%ux%u filters=%zu",
         obs_source_get_name(parent), obs_source_get_id(parent),
         obs_source_get_base_width(parent), obs_source_get_base_height(parent),
         obs_source_filter_count(parent));
    obs_data_t *settings = obs_source_get_settings(parent);
    if (settings) {
        VISION_LOG(LOG_INFO, "Face debug parent settings=%s", obs_data_get_json(settings));
        obs_data_release(settings);
    }
}

static void face_render(void *data, gs_effect_t *)
{
    auto *filter = static_cast<vision_filter_data *>(data);
    obs_source_t *parent = obs_filter_get_parent(filter->source);
    if (!parent || !obs_source_process_filter_begin_with_color_space(
                         filter->source, GS_RGBA, GS_CS_SRGB,
                         OBS_ALLOW_DIRECT_RENDERING))
        return;
    log_source_chain_once(filter, parent);
    refresh_capture_window(filter, parent);

    ++filter->frame_counter;
    render_faces(filter, obs_source_get_base_width(parent),
                 obs_source_get_base_height(parent));
    obs_source_process_filter_end(filter->source, filter->effect, 0, 0);
}

static void filter_destroy(void *data)
{
    auto *filter = static_cast<vision_filter_data *>(data);
    filter->stopping.store(true);
    filter->detection_cv.notify_all();
    if (filter->x11_capture_thread.joinable())
        filter->x11_capture_thread.join();
    if (filter->detector_thread.joinable())
        filter->detector_thread.join();

    obs_enter_graphics();
    if (filter->face_only) {
        gs_image_file_ex_free(&filter->sunglasses_image);
        gs_image_file_ex_free(&filter->pirate_hat_image);
        gs_image_file_ex_free(&filter->clown_mask_image);
        gs_image_file_ex_free(&filter->darth_vader_image);
        gs_image_file_ex_free(&filter->mustache_image);
        gs_image_file_ex_free(&filter->emotion_image);
    }
    gs_effect_destroy(filter->effect);
    obs_leave_graphics();
    delete filter;
}

static void *filter_create(obs_data_t *settings, obs_source_t *source,
                           bool face_only, const char *effect_name)
{
    auto *filter = new vision_filter_data;
    filter->source = source;
    filter->face_only = face_only;

    std::string effect_relative = std::string("effects/") + effect_name;
    char *effect_path = obs_module_file(effect_relative.c_str());
    char *model_path = face_only ? obs_module_file("models/face_detection_yunet_2026may.onnx") : nullptr;
    char *sunglasses_path = face_only ? overlay_path(settings, "sunglasses_image_path", "use_default_sunglasses", "images/sunglasses.png") : nullptr;
    char *pirate_hat_path = face_only ? overlay_path(settings, "pirate_hat_image_path", "use_default_pirate_hat", "images/pirate_hat.png") : nullptr;
    char *clown_mask_path = face_only ? overlay_path(settings, "clown_mask_image_path", "use_default_clown_mask", "images/clown_mask.png") : nullptr;
    char *darth_vader_path = face_only ? overlay_path(settings, "darth_vader_image_path", "use_default_darth_vader", "images/darth_vader_mask.png") : nullptr;
    char *mustache_path = face_only ? overlay_path(settings, "mustache_image_path", "use_default_mustache", "images/mustache.png") : nullptr;
    char *emotion_image_path = face_only ? obs_module_file("images/emotion_emoji_atlas.png") : nullptr;
    char *emotion_model_path = face_only ? obs_module_file(
        "models/emotion-ferplus-8.onnx") : nullptr;
    char *error = nullptr;

    obs_enter_graphics();
    filter->effect = gs_effect_create_from_file(effect_path, &error);
    obs_leave_graphics();

    if (!filter->effect) {
        VISION_LOG(LOG_ERROR, "Could not load effect: %s", error ? error : effect_path);
        bfree(error);
        bfree(effect_path);
        bfree(model_path);
        bfree(sunglasses_path);
        bfree(pirate_hat_path);
        bfree(clown_mask_path);
        bfree(darth_vader_path);
        bfree(mustache_path);
        bfree(emotion_image_path);
        bfree(emotion_model_path);
        delete filter;
        return nullptr;
    }

    if (face_only) {
        gs_image_file_ex_init(&filter->sunglasses_image, sunglasses_path, GS_IMAGE_ALPHA_STRAIGHT);
        obs_enter_graphics();
        gs_image_file_ex_init_texture(&filter->sunglasses_image);
        obs_leave_graphics();
        filter->sunglasses_image_ready = filter->sunglasses_image.loaded &&
                                          filter->sunglasses_image.texture != nullptr;
        if (!filter->sunglasses_image_ready)
            VISION_LOG(LOG_WARNING, "Could not load sunglasses overlay: %s", sunglasses_path);
        else
            VISION_LOG(LOG_INFO, "Loaded sunglasses overlay texture %ux%u",
                 filter->sunglasses_image.cx, filter->sunglasses_image.cy);
        gs_image_file_ex_init(&filter->pirate_hat_image, pirate_hat_path, GS_IMAGE_ALPHA_STRAIGHT);
        obs_enter_graphics();
        gs_image_file_ex_init_texture(&filter->pirate_hat_image);
        obs_leave_graphics();
        filter->pirate_hat_image_ready = filter->pirate_hat_image.loaded &&
                                          filter->pirate_hat_image.texture != nullptr;
        if (!filter->pirate_hat_image_ready)
            VISION_LOG(LOG_WARNING, "Could not load pirate hat overlay: %s", pirate_hat_path);
        else
            VISION_LOG(LOG_INFO, "Loaded pirate hat overlay texture %ux%u",
                 filter->pirate_hat_image.cx, filter->pirate_hat_image.cy);
        gs_image_file_ex_init(&filter->clown_mask_image, clown_mask_path, GS_IMAGE_ALPHA_STRAIGHT);
        obs_enter_graphics();
        gs_image_file_ex_init_texture(&filter->clown_mask_image);
        obs_leave_graphics();
        filter->clown_mask_image_ready = filter->clown_mask_image.loaded &&
                                          filter->clown_mask_image.texture != nullptr;
        if (!filter->clown_mask_image_ready)
            VISION_LOG(LOG_WARNING, "Could not load clown mask overlay: %s", clown_mask_path);
        else
            VISION_LOG(LOG_INFO, "Loaded clown mask overlay texture %ux%u",
                 filter->clown_mask_image.cx, filter->clown_mask_image.cy);
        gs_image_file_ex_init(&filter->darth_vader_image, darth_vader_path, GS_IMAGE_ALPHA_STRAIGHT);
        obs_enter_graphics();
        gs_image_file_ex_init_texture(&filter->darth_vader_image);
        obs_leave_graphics();
        filter->darth_vader_image_ready = filter->darth_vader_image.loaded &&
                                           filter->darth_vader_image.texture != nullptr;
        if (!filter->darth_vader_image_ready)
            VISION_LOG(LOG_WARNING, "Could not load Darth Vader mask overlay: %s", darth_vader_path);
        else
            VISION_LOG(LOG_INFO, "Loaded Darth Vader mask overlay texture %ux%u",
                 filter->darth_vader_image.cx, filter->darth_vader_image.cy);
        gs_image_file_ex_init(&filter->mustache_image, mustache_path, GS_IMAGE_ALPHA_STRAIGHT);
        obs_enter_graphics();
        gs_image_file_ex_init_texture(&filter->mustache_image);
        obs_leave_graphics();
        filter->mustache_image_ready = filter->mustache_image.loaded &&
                                               filter->mustache_image.texture != nullptr;
        if (!filter->mustache_image_ready)
            VISION_LOG(LOG_WARNING, "Could not load mustache overlay: %s", mustache_path);
        gs_image_file_ex_init(&filter->emotion_image, emotion_image_path, GS_IMAGE_ALPHA_STRAIGHT);
        obs_enter_graphics();
        gs_image_file_ex_init_texture(&filter->emotion_image);
        obs_leave_graphics();
        filter->emotion_image_ready = filter->emotion_image.loaded &&
                                      filter->emotion_image.texture != nullptr;
        try {
            filter->emotion_net = cv::dnn::readNet(emotion_model_path);
        } catch (const cv::Exception &error) {
            VISION_LOG(LOG_WARNING, "Could not load emotion model: %s", error.what());
        }
        filter->emotion_net_ready = !filter->emotion_net.empty();
        filter->face_detector = cv::FaceDetectorYN::create(
            model_path, "", cv::Size(320, 320), 0.35f, 0.3f, 5000);
        filter->face_detector_ready = !filter->face_detector.empty();
        if (!filter->face_detector_ready)
            VISION_LOG(LOG_WARNING, "Could not load face model: %s", model_path);
        else
            VISION_LOG(LOG_INFO, "Face detection filter loaded YuNet model");
    }

    filter->threshold_param = gs_effect_get_param_by_name(filter->effect, "threshold");
    filter->strength_param = gs_effect_get_param_by_name(filter->effect, "strength");
    filter->outline_color_param = gs_effect_get_param_by_name(filter->effect, "outline_color");
    filter->fill_color_param = gs_effect_get_param_by_name(filter->effect, "fill_color");
    filter->texel_size_param = gs_effect_get_param_by_name(filter->effect, "texel_size");
    filter->color_levels_param = gs_effect_get_param_by_name(filter->effect, "color_levels");
    filter->saturation_param = gs_effect_get_param_by_name(filter->effect, "saturation");
    filter->fill_strength_param = gs_effect_get_param_by_name(filter->effect, "fill_strength");
    filter->comic_strength_param = gs_effect_get_param_by_name(filter->effect, "comic_strength");
    filter->face_count_param = gs_effect_get_param_by_name(filter->effect, "face_count");

    filter->face_box_color_param = gs_effect_get_param_by_name(filter->effect, "face_box_color");
    filter->face_box_width_param = gs_effect_get_param_by_name(filter->effect, "face_box_width");
    filter->sunglasses_box_param = gs_effect_get_param_by_name(filter->effect, "sunglasses_box");
    filter->sunglasses_angle_param = gs_effect_get_param_by_name(filter->effect, "sunglasses_angle");
    filter->sunglasses_image_param = gs_effect_get_param_by_name(filter->effect, "sunglasses_image");
    filter->pirate_hat_box_param = gs_effect_get_param_by_name(filter->effect, "pirate_hat_box");
    filter->pirate_hat_angle_param = gs_effect_get_param_by_name(filter->effect, "pirate_hat_angle");
    filter->pirate_hat_image_param = gs_effect_get_param_by_name(filter->effect, "pirate_hat_image");
    filter->clown_mask_box_param = gs_effect_get_param_by_name(filter->effect, "clown_mask_box");
    filter->clown_mask_angle_param = gs_effect_get_param_by_name(filter->effect, "clown_mask_angle");
    filter->clown_mask_image_param = gs_effect_get_param_by_name(filter->effect, "clown_mask_image");
    filter->emotion_image_param = gs_effect_get_param_by_name(filter->effect, "emotion_image");
    filter->emotion_alpha_param = gs_effect_get_param_by_name(filter->effect, "emotion_alpha");
    filter->emotion_panel_alpha_param = gs_effect_get_param_by_name(filter->effect, "emotion_panel_alpha");
    filter->emotion_panel_count_param = gs_effect_get_param_by_name(filter->effect, "emotion_panel_count");
    filter->emotion_panel_corner_param = gs_effect_get_param_by_name(filter->effect, "emotion_panel_corner");
    filter->emotion_panel_margin_x_param = gs_effect_get_param_by_name(filter->effect, "emotion_panel_margin_x");
    filter->emotion_panel_margin_y_param = gs_effect_get_param_by_name(filter->effect, "emotion_panel_margin_y");
    for (size_t i = 0; i < filter->emotion_panel_score_params.size(); ++i) {
        filter->emotion_panel_score_params[i] = gs_effect_get_param_by_name(
            filter->effect, emotion_param_name("emotion_panel_score", i).c_str());
        filter->emotion_panel_icon_params[i] = gs_effect_get_param_by_name(
            filter->effect, emotion_param_name("emotion_panel_icon", i).c_str());
    }
    for (size_t i = 0; i < MAX_FACE_BOXES; ++i) {
        filter->emotion_box_params[i] = gs_effect_get_param_by_name(
            filter->effect, emotion_param_name("emotion_box", i).c_str());
        filter->emotion_uv_params[i] = gs_effect_get_param_by_name(
            filter->effect, emotion_param_name("emotion_uv", i).c_str());
    }
    for (size_t i = MAX_FACE_BOXES; i < PANEL_EMOTION_COUNT; ++i) {
        filter->emotion_box_params[i] = nullptr;
        filter->emotion_uv_params[i] = nullptr;
    }

    for (size_t i = 0; i < MAX_FACE_BOXES; ++i) {
        const std::string name = "face_box" + std::to_string(i);
        filter->face_box_params[i] = gs_effect_get_param_by_name(filter->effect, name.c_str());
        for (size_t landmark = 0; landmark < 3; ++landmark) {
            const std::string landmark_name = "face_landmarks" + std::to_string(i) + "_" +
                                              std::to_string(landmark);
            filter->landmark_params[i][landmark] =
                gs_effect_get_param_by_name(filter->effect, landmark_name.c_str());
        }

    }

    bfree(effect_path);
    bfree(model_path);
    bfree(sunglasses_path);
    bfree(pirate_hat_path);
    bfree(clown_mask_path);
    bfree(darth_vader_path);
    bfree(mustache_path);
    bfree(emotion_image_path);
    bfree(emotion_model_path);
    if (face_only) {
        face_update(filter, settings);
        filter->detector_thread = std::thread(detector_loop, filter);
        filter->x11_capture_thread = std::thread(x11_capture_loop, filter);
    } else {
        contour_update(filter, settings);
    }
    return filter;
}

static void *contour_create(obs_data_t *settings, obs_source_t *source)
{
    return filter_create(settings, source, false, "contour.effect");
}

static void *face_create(obs_data_t *settings, obs_source_t *source)
{
    return filter_create(settings, source, true, "face.effect");
}

static obs_source_info contour_info = {};
static obs_source_info face_info = {};

} // namespace

extern "C" bool vision_filter_register(void)
{
    contour_info.id = "vision_contour_filter";
    contour_info.type = OBS_SOURCE_TYPE_FILTER;
    contour_info.output_flags = OBS_SOURCE_VIDEO;
    contour_info.get_name = contour_filter_name;
    contour_info.create = contour_create;
    contour_info.destroy = filter_destroy;
    contour_info.get_defaults = contour_defaults;
    contour_info.get_properties = contour_properties;
    contour_info.update = contour_update;
    contour_info.video_render = contour_render;

    face_info.id = "vision_face_filter";
    face_info.type = OBS_SOURCE_TYPE_FILTER;
    face_info.output_flags = OBS_SOURCE_VIDEO;
    face_info.get_name = face_filter_name;
    face_info.create = face_create;
    face_info.destroy = filter_destroy;
    face_info.get_defaults = face_defaults;
    face_info.get_properties = face_properties;
    face_info.update = face_update;
    face_info.video_render = face_render;

    obs_register_source(&contour_info);
    obs_register_source(&face_info);
    return true;
}
