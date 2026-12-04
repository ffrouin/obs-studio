#include <obs/obs-module.h>
#include <obs/graphics/graphics.h>
#include <obs/util/dstr.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

OBS_DECLARE_MODULE()
OBS_MODULE_USE_DEFAULT_LOCALE("obs-audio-graphics-filter", "en-US")

namespace {
constexpr char SOURCE_ID[] = "obs_audio_spectrum_filter";
constexpr size_t FFT_SIZE = 512;
constexpr size_t SPECTRUM_BINS = FFT_SIZE / 2;
constexpr uint32_t SPECTRUM_WIDTH = 256;
constexpr uint32_t DEFAULT_SAMPLE_RATE = 48000;

struct source_lookup {
	const char *name;
	obs_source_t *result;
};

struct spectrum_filter {
	obs_source_t *source = nullptr;
	obs_source_t *audio_source = nullptr;
	gs_effect_t *effect = nullptr;
	gs_texture_t *spectrum_texture = nullptr;
	gs_eparam_t *spectrum_param = nullptr;
	gs_eparam_t *overlay_height_param = nullptr;
	gs_eparam_t *overlay_opacity_param = nullptr;
	gs_eparam_t *band1_level_param = nullptr;
	gs_eparam_t *band2_level_param = nullptr;
	gs_eparam_t *band3_level_param = nullptr;
	gs_eparam_t *band1_transform_param = nullptr;
	gs_eparam_t *band2_transform_param = nullptr;
	gs_eparam_t *band3_transform_param = nullptr;
	gs_eparam_t *show_spectrum_panel_param = nullptr;

	std::mutex mutex;
	std::array<float, FFT_SIZE> windowed{};
	std::array<float, SPECTRUM_BINS> magnitudes{};
	std::array<uint8_t, SPECTRUM_WIDTH * 4> texture_data{};
	size_t buffered = 0;
	uint32_t sample_rate = DEFAULT_SAMPLE_RATE;
	float band_min[3] = {20.0f, 250.0f, 2000.0f};
	float band_max[3] = {250.0f, 2000.0f, 8000.0f};
	float overlay_height = 0.30f;
	float overlay_opacity = 0.85f;
	float response_smoothing = 0.90f;
	float smoothed_band_levels[3] = {0.0f, 0.0f, 0.0f};
	int band_transform[3] = {0, 0, 0};
	bool show_spectrum_panel = true;
	bool graphics_ready = false;
};

static const char *filter_name(void *)
{
	return "Audio Spectrum Overlay";
}

static float clampf(float value, float lo, float hi)
{
	return std::max(lo, std::min(value, hi));
}

static void calculate_fft(spectrum_filter *filter)
{
	std::array<std::complex<float>, FFT_SIZE> values{};
	for (size_t i = 0; i < FFT_SIZE; ++i) {
		const float hann = 0.5f * (1.0f - std::cos(2.0f * static_cast<float>(M_PI) * i / (FFT_SIZE - 1)));
		values[i] = std::complex<float>(filter->windowed[i] * hann, 0.0f);
	}

	for (size_t i = 1, j = 0; i < FFT_SIZE; ++i) {
		size_t bit = FFT_SIZE >> 1;
		for (; j & bit; bit >>= 1)
			j ^= bit;
		j ^= bit;
		if (i < j)
			std::swap(values[i], values[j]);
	}

	for (size_t len = 2; len <= FFT_SIZE; len <<= 1) {
		const float angle = -2.0f * static_cast<float>(M_PI) / static_cast<float>(len);
		const std::complex<float> wlen(std::cos(angle), std::sin(angle));
		for (size_t i = 0; i < FFT_SIZE; i += len) {
			std::complex<float> w(1.0f, 0.0f);
			for (size_t j = 0; j < len / 2; ++j) {
				const auto u = values[i + j];
				const auto v = values[i + j + len / 2] * w;
				values[i + j] = u + v;
				values[i + j + len / 2] = u - v;
				w *= wlen;
			}
		}
	}

	const float normalizer = 2.0f / static_cast<float>(FFT_SIZE);
	for (size_t i = 0; i < SPECTRUM_BINS; ++i) {
		const float magnitude = std::abs(values[i]) * normalizer;
		// Use a conventional dBFS display range: 0 dBFS is the top,
		// -60 dBFS is the bottom. This also makes band modulation useful
		// with normal programme audio instead of only near-full-scale peaks.
		const float dbfs = 20.0f * std::log10(std::max(magnitude, 0.000001f));
		filter->magnitudes[i] = clampf((dbfs + 60.0f) / 60.0f, 0.0f, 1.0f);
	}
}

static void audio_capture(void *param, obs_source_t *, const struct audio_data *audio, bool muted)
{
	auto *filter = static_cast<spectrum_filter *>(param);
	if (!audio || !audio->data[0] || muted)
		return;

	// OBS source capture callbacks provide the active audio stream.  This first
	// prototype consumes the first float plane and averages the FFT window.
	const float *samples = reinterpret_cast<const float *>(audio->data[0]);
	std::lock_guard<std::mutex> lock(filter->mutex);
	for (uint32_t i = 0; i < audio->frames; ++i) {
		filter->windowed[filter->buffered++] = samples[i];
		if (filter->buffered == FFT_SIZE) {
			calculate_fft(filter);
			filter->buffered = 0;
		}
	}
}

static bool find_source_by_name(void *param, obs_source_t *candidate)
{
	auto *state = static_cast<source_lookup *>(param);
	if (std::strcmp(obs_source_get_name(candidate), state->name) == 0) {
		state->result = obs_source_get_ref(candidate);
		return false;
	}
	return true;
}

static void detach_audio_source(spectrum_filter *filter)
{
	if (!filter->audio_source)
		return;
	obs_source_remove_audio_capture_callback(filter->audio_source, audio_capture, filter);
	obs_source_release(filter->audio_source);
	filter->audio_source = nullptr;
}

static void attach_audio_source(spectrum_filter *filter, const char *name)
{
	detach_audio_source(filter);
	if (!name || !*name)
		return;

	source_lookup state{name, nullptr};
	obs_enum_sources(find_source_by_name, &state);
	if (state.result) {
		filter->audio_source = state.result;
		obs_source_add_audio_capture_callback(filter->audio_source, audio_capture, filter);
		blog(LOG_INFO, "Audio Spectrum Overlay: attached to audio source '%s'", name);
	} else {
		blog(LOG_WARNING, "Audio Spectrum Overlay: audio source '%s' was not found", name);
	}
}

static bool add_source_property(void *param, obs_source_t *source)
{
	auto *property = static_cast<obs_property_t *>(param);
	const char *name = obs_source_get_name(source);
	if (name && *name)
		obs_property_list_add_string(property, name, name);
	return true;
}

static obs_property_t *add_transform_property(obs_properties_t *props, const char *name, const char *description)
{
	auto *property = obs_properties_add_list(props, name, description, OBS_COMBO_TYPE_LIST, OBS_COMBO_FORMAT_INT);
	obs_property_list_add_int(property, "None", 0);
	obs_property_list_add_int(property, "Tint", 1);
	obs_property_list_add_int(property, "Brightness", 2);
	obs_property_list_add_int(property, "Pulse zoom", 3);
	obs_property_list_add_int(property, "Wave distortion", 4);
	obs_property_list_add_int(property, "Chromatic shift", 5);
	obs_property_list_add_int(property, "Posterize", 6);
	obs_property_list_add_int(property, "Solarize", 7);
	obs_property_list_add_int(property, "Neon edge", 8);
	obs_property_list_add_int(property, "Vignette", 9);
	obs_property_list_add_int(property, "Scanlines", 10);
	obs_property_list_add_int(property, "Mirror", 11);
	obs_property_list_add_int(property, "Pixelate", 12);
	return property;
}

static obs_properties_t *filter_properties(void *data)
{
	(void)data;
	auto *props = obs_properties_create();
	obs_property_t *source = obs_properties_add_list(props, "audio_source", "Audio source", OBS_COMBO_TYPE_LIST,
								OBS_COMBO_FORMAT_STRING);
		obs_property_list_add_string(source, "", "None");
	obs_enum_sources(add_source_property, source);

	obs_properties_add_float_slider(props, "band1_min", "Band 1 minimum (Hz)", 20.0, 20000.0, 10.0);
	obs_properties_add_float_slider(props, "band1_max", "Band 1 maximum (Hz)", 20.0, 20000.0, 10.0);
	obs_properties_add_float_slider(props, "band2_min", "Band 2 minimum (Hz)", 20.0, 20000.0, 10.0);
	obs_properties_add_float_slider(props, "band2_max", "Band 2 maximum (Hz)", 20.0, 20000.0, 10.0);
	obs_properties_add_float_slider(props, "band3_min", "Band 3 minimum (Hz)", 20.0, 20000.0, 10.0);
	obs_properties_add_float_slider(props, "band3_max", "Band 3 maximum (Hz)", 20.0, 20000.0, 10.0);
	add_transform_property(props, "band1_transform", "Band 1 transformation");
	add_transform_property(props, "band2_transform", "Band 2 transformation");
	add_transform_property(props, "band3_transform", "Band 3 transformation");
	obs_properties_add_float_slider(props, "overlay_height", "Overlay height", 0.05, 0.80, 0.01);
	obs_properties_add_float_slider(props, "overlay_opacity", "Overlay opacity", 0.05, 1.0, 0.01);
	obs_properties_add_float_slider(props, "response_smoothing", "Transformation smoothing (higher = slower)", 0.0, 0.98,
						0.01);
	obs_properties_add_bool(props, "show_spectrum_panel", "Display spectrum analysis panel");
	return props;
}

static void filter_defaults(obs_data_t *settings)
{
	obs_data_set_default_string(settings, "audio_source", "");
	obs_data_set_default_double(settings, "band1_min", 20.0);
	obs_data_set_default_double(settings, "band1_max", 250.0);
	obs_data_set_default_double(settings, "band2_min", 250.0);
	obs_data_set_default_double(settings, "band2_max", 2000.0);
	obs_data_set_default_double(settings, "band3_min", 2000.0);
	obs_data_set_default_double(settings, "band3_max", 8000.0);
	obs_data_set_default_int(settings, "band1_transform", 0);
	obs_data_set_default_int(settings, "band2_transform", 0);
	obs_data_set_default_int(settings, "band3_transform", 0);
	obs_data_set_default_double(settings, "overlay_height", 0.30);
	obs_data_set_default_double(settings, "overlay_opacity", 0.85);
	obs_data_set_default_double(settings, "response_smoothing", 0.90);
	obs_data_set_default_bool(settings, "show_spectrum_panel", true);
}

static void filter_update(void *data, obs_data_t *settings)
{
	auto *filter = static_cast<spectrum_filter *>(data);
	const char *source_name = obs_data_get_string(settings, "audio_source");
	filter->band_min[0] = static_cast<float>(obs_data_get_double(settings, "band1_min"));
	filter->band_max[0] = static_cast<float>(obs_data_get_double(settings, "band1_max"));
	filter->band_min[1] = static_cast<float>(obs_data_get_double(settings, "band2_min"));
	filter->band_max[1] = static_cast<float>(obs_data_get_double(settings, "band2_max"));
	filter->band_min[2] = static_cast<float>(obs_data_get_double(settings, "band3_min"));
	filter->band_max[2] = static_cast<float>(obs_data_get_double(settings, "band3_max"));
	filter->band_transform[0] = static_cast<int>(obs_data_get_int(settings, "band1_transform"));
	filter->band_transform[1] = static_cast<int>(obs_data_get_int(settings, "band2_transform"));
	filter->band_transform[2] = static_cast<int>(obs_data_get_int(settings, "band3_transform"));
	filter->overlay_height = static_cast<float>(obs_data_get_double(settings, "overlay_height"));
	filter->overlay_opacity = static_cast<float>(obs_data_get_double(settings, "overlay_opacity"));
	filter->response_smoothing = clampf(static_cast<float>(obs_data_get_double(settings, "response_smoothing")), 0.0f, 0.98f);
	filter->show_spectrum_panel = obs_data_get_bool(settings, "show_spectrum_panel");

	for (int i = 0; i < 3; ++i) {
		filter->band_min[i] = clampf(filter->band_min[i], 20.0f, 20000.0f);
		filter->band_max[i] = clampf(filter->band_max[i], filter->band_min[i], 20000.0f);
	}
	attach_audio_source(filter, source_name);
}

static void filter_render(void *data, gs_effect_t *)
{
	auto *filter = static_cast<spectrum_filter *>(data);
	obs_source_t *parent = obs_filter_get_parent(filter->source);
	if (!parent || !obs_source_process_filter_begin(filter->source, GS_RGBA, OBS_ALLOW_DIRECT_RENDERING))
		return;

	std::array<uint8_t, SPECTRUM_WIDTH * 4> pixels{};
	float band_levels[3] = {0.0f, 0.0f, 0.0f};
	{
		std::lock_guard<std::mutex> lock(filter->mutex);
		const float nyquist = static_cast<float>(filter->sample_rate) * 0.5f;
		int band_counts[3] = {0, 0, 0};
		for (size_t bin = 0; bin < SPECTRUM_BINS; ++bin) {
			const float frequency = nyquist * static_cast<float>(bin) / static_cast<float>(SPECTRUM_BINS);
			for (int b = 0; b < 3; ++b) {
				if (frequency >= filter->band_min[b] && frequency < filter->band_max[b]) {
					band_levels[b] += filter->magnitudes[bin];
					band_counts[b]++;
					break;
				}
			}
		}
		for (int b = 0; b < 3; ++b) {
			if (band_counts[b] > 0)
				band_levels[b] /= static_cast<float>(band_counts[b]);
			const float response = 1.0f - filter->response_smoothing;
			filter->smoothed_band_levels[b] +=
				(band_levels[b] - filter->smoothed_band_levels[b]) * response;
		}
		for (uint32_t x = 0; x < SPECTRUM_WIDTH; ++x) {
			const size_t bin = std::min(SPECTRUM_BINS - 1, static_cast<size_t>(x) * SPECTRUM_BINS / SPECTRUM_WIDTH);
			const float frequency = nyquist * static_cast<float>(bin) / static_cast<float>(SPECTRUM_BINS);
			int band = -1;
			for (int b = 0; b < 3; ++b) {
				if (frequency >= filter->band_min[b] && frequency < filter->band_max[b]) {
					band = b;
					break;
				}
			}
			const uint8_t level = static_cast<uint8_t>(clampf(filter->magnitudes[bin], 0.0f, 1.0f) * 255.0f);
			// Keep all bands in a cohesive light-green/mint palette while
			// retaining subtle shade differences between the three ranges.
			const uint8_t colors[3][3] = {{150, 255, 180}, {105, 240, 145}, {195, 255, 210}};
			const uint8_t *color = band >= 0 ? colors[band] : colors[0];
			pixels[x * 4 + 0] = static_cast<uint8_t>(color[0] * level / 255);
			pixels[x * 4 + 1] = static_cast<uint8_t>(color[1] * level / 255);
			pixels[x * 4 + 2] = static_cast<uint8_t>(color[2] * level / 255);
			pixels[x * 4 + 3] = 255;
		}
	}

	obs_enter_graphics();
	if (!filter->graphics_ready) {
		char *error = nullptr;
		const char *path = obs_module_file("audio-spectrum.effect");
		filter->effect = gs_effect_create_from_file(path, &error);
		bfree((void *)path);
		if (!filter->effect) {
			blog(LOG_ERROR, "Audio Spectrum Overlay: effect load failed: %s", error ? error : "unknown error");
			bfree(error);
		} else {
			filter->spectrum_param = gs_effect_get_param_by_name(filter->effect, "spectrum_texture");
			filter->overlay_height_param = gs_effect_get_param_by_name(filter->effect, "overlay_height");
			filter->overlay_opacity_param = gs_effect_get_param_by_name(filter->effect, "overlay_opacity");
			filter->band1_level_param = gs_effect_get_param_by_name(filter->effect, "band1_level");
			filter->band2_level_param = gs_effect_get_param_by_name(filter->effect, "band2_level");
			filter->band3_level_param = gs_effect_get_param_by_name(filter->effect, "band3_level");
			filter->band1_transform_param = gs_effect_get_param_by_name(filter->effect, "band1_transform");
			filter->band2_transform_param = gs_effect_get_param_by_name(filter->effect, "band2_transform");
			filter->band3_transform_param = gs_effect_get_param_by_name(filter->effect, "band3_transform");
			filter->show_spectrum_panel_param = gs_effect_get_param_by_name(filter->effect, "show_spectrum_panel");
			filter->spectrum_texture = gs_texture_create(SPECTRUM_WIDTH, 1, GS_RGBA, 1, nullptr, GS_DYNAMIC);
			filter->graphics_ready = filter->spectrum_texture != nullptr;
		}
	}
	if (filter->graphics_ready) {
		gs_texture_set_image(filter->spectrum_texture, pixels.data(), SPECTRUM_WIDTH * 4, false);
		gs_effect_set_texture(filter->spectrum_param, filter->spectrum_texture);
		gs_effect_set_float(filter->overlay_height_param, filter->overlay_height);
		gs_effect_set_float(filter->overlay_opacity_param, filter->overlay_opacity);
		gs_effect_set_float(filter->band1_level_param, filter->smoothed_band_levels[0]);
		gs_effect_set_float(filter->band2_level_param, filter->smoothed_band_levels[1]);
		gs_effect_set_float(filter->band3_level_param, filter->smoothed_band_levels[2]);
		gs_effect_set_int(filter->band1_transform_param, filter->band_transform[0]);
		gs_effect_set_int(filter->band2_transform_param, filter->band_transform[1]);
		gs_effect_set_int(filter->band3_transform_param, filter->band_transform[2]);
		gs_effect_set_int(filter->show_spectrum_panel_param, filter->show_spectrum_panel ? 1 : 0);
		obs_source_process_filter_end(filter->source, filter->effect, 0, 0);
	} else {
		obs_source_process_filter_end(filter->source, obs_get_base_effect(OBS_EFFECT_DEFAULT), 0, 0);
	}
	obs_leave_graphics();
}

static void *filter_create(obs_data_t *settings, obs_source_t *source)
{
	auto *filter = new spectrum_filter;
	filter->source = source;
	obs_audio_info audio_info{};
	if (obs_get_audio_info(&audio_info) && audio_info.samples_per_sec)
		filter->sample_rate = audio_info.samples_per_sec;
	filter_update(filter, settings);
	return filter;
}

static void filter_destroy(void *data)
{
	auto *filter = static_cast<spectrum_filter *>(data);
	detach_audio_source(filter);
	obs_enter_graphics();
	if (filter->spectrum_texture)
		gs_texture_destroy(filter->spectrum_texture);
	if (filter->effect)
		gs_effect_destroy(filter->effect);
	obs_leave_graphics();
	delete filter;
}

static obs_source_info filter_info = [] {
	obs_source_info info{};
	info.id = SOURCE_ID;
	info.type = OBS_SOURCE_TYPE_FILTER;
	info.output_flags = OBS_SOURCE_VIDEO;
	info.get_name = filter_name;
	info.create = filter_create;
	info.destroy = filter_destroy;
	info.get_defaults = filter_defaults;
	info.get_properties = filter_properties;
	info.update = filter_update;
	info.video_render = filter_render;
	return info;
}();
} // namespace

bool obs_module_load(void)
{
	obs_register_source(&filter_info);
	blog(LOG_INFO, "Audio Spectrum Overlay filter loaded");
	return true;
}
