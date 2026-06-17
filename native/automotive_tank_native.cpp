#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <queue>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

struct Array2D {
    py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> array;
    py::buffer_info info;
    int height;
    int width;
    const std::uint8_t* data;

    explicit Array2D(py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> input)
        : array(std::move(input)), info(array.request()) {
        if (info.ndim != 2) {
            throw std::runtime_error("expected a 2D array");
        }
        height = static_cast<int>(info.shape[0]);
        width = static_cast<int>(info.shape[1]);
        data = static_cast<const std::uint8_t*>(info.ptr);
    }

    bool at(int y, int x) const {
        return data[y * width + x] != 0;
    }
};

inline int index2d(int y, int x, int width) {
    return y * width + x;
}

std::vector<std::vector<int>> connected_components(const std::vector<std::uint8_t>& mask, int height, int width) {
    std::vector<std::uint8_t> visited(mask.size(), 0);
    std::vector<std::vector<int>> components;
    const int dx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    const int dy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            int start = index2d(y, x, width);
            if (!mask[start] || visited[start]) {
                continue;
            }
            std::vector<int> component;
            std::queue<int> queue;
            visited[start] = 1;
            queue.push(start);
            while (!queue.empty()) {
                int current = queue.front();
                queue.pop();
                component.push_back(current);
                int cy = current / width;
                int cx = current - cy * width;
                for (int k = 0; k < 8; ++k) {
                    int nx = cx + dx[k];
                    int ny = cy + dy[k];
                    if (nx < 0 || nx >= width || ny < 0 || ny >= height) {
                        continue;
                    }
                    int ni = index2d(ny, nx, width);
                    if (mask[ni] && !visited[ni]) {
                        visited[ni] = 1;
                        queue.push(ni);
                    }
                }
            }
            components.push_back(std::move(component));
        }
    }
    return components;
}

py::array_t<bool> bool_array_from_vector(const std::vector<std::uint8_t>& values, int height, int width) {
    py::array_t<bool> output({height, width});
    auto info = output.request();
    bool* ptr = static_cast<bool*>(info.ptr);
    for (std::size_t i = 0; i < values.size(); ++i) {
        ptr[i] = values[i] != 0;
    }
    return output;
}

float average_mm_per_px(int height, int width, float world_width_mm, float world_depth_mm) {
    return 0.5f * (world_width_mm / std::max(1, width) + world_depth_mm / std::max(1, height));
}

std::vector<std::uint8_t> inflate_obstacles(
    const Array2D& obstacle_mask,
    float world_width_mm,
    float world_depth_mm,
    float vehicle_half_width_mm,
    float safety_margin_mm) {
    int radius = std::max(
        1,
        static_cast<int>(std::lround((vehicle_half_width_mm + safety_margin_mm) /
                                     average_mm_per_px(obstacle_mask.height, obstacle_mask.width, world_width_mm, world_depth_mm))));
    int radius_sq = radius * radius;
    std::vector<std::uint8_t> inflated(static_cast<std::size_t>(obstacle_mask.height * obstacle_mask.width), 0);

    for (int y = 0; y < obstacle_mask.height; ++y) {
        for (int x = 0; x < obstacle_mask.width; ++x) {
            if (!obstacle_mask.at(y, x)) {
                continue;
            }
            for (int dy = -radius; dy <= radius; ++dy) {
                int ny = y + dy;
                if (ny < 0 || ny >= obstacle_mask.height) {
                    continue;
                }
                for (int dx = -radius; dx <= radius; ++dx) {
                    int nx = x + dx;
                    if (nx < 0 || nx >= obstacle_mask.width || dx * dx + dy * dy > radius_sq) {
                        continue;
                    }
                    inflated[index2d(ny, nx, obstacle_mask.width)] = 1;
                }
            }
        }
    }
    return inflated;
}

std::vector<std::pair<int, int>> obstacle_points_from_mask(const std::vector<std::uint8_t>& mask, int height, int width) {
    std::vector<std::pair<int, int>> points;
    points.reserve(mask.size() / 8);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            if (mask[index2d(y, x, width)]) {
                points.emplace_back(x, y);
            }
        }
    }
    return points;
}

float clearance_px_to_obstacles(int x, int y, const std::vector<std::pair<int, int>>& obstacles) {
    if (obstacles.empty()) {
        return 1.0e6f;
    }
    int best_sq = std::numeric_limits<int>::max();
    for (const auto& point : obstacles) {
        int dx = x - point.first;
        int dy = y - point.second;
        int dist_sq = dx * dx + dy * dy;
        if (dist_sq < best_sq) {
            best_sq = dist_sq;
        }
    }
    return std::sqrt(static_cast<float>(best_sq));
}

}  // namespace

py::tuple build_bev_masks(
    py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> floor_mask_input,
    int bev_height,
    int bev_width,
    float fx,
    float fy,
    float cx,
    float cy,
    float pitch_sin,
    float pitch_cos,
    float camera_height_mm,
    float world_width_mm,
    float world_depth_mm,
    float near_mm,
    float obstacle_near_keep_mm,
    int obstacle_min_area_px) {
    Array2D floor_mask(std::move(floor_mask_input));
    const int image_height = floor_mask.height;
    const int image_width = floor_mask.width;
    const int bev_size = bev_height * bev_width;

    std::vector<std::uint8_t> traversable(bev_size, 0);
    std::vector<std::uint8_t> obstacle_candidate(bev_size, 0);
    std::vector<std::uint8_t> obstacle(bev_size, 0);
    std::vector<std::uint8_t> observed(bev_size, 0);
    std::vector<float> ground_z(bev_size, 0.0f);

    const float x_min = -world_width_mm * 0.5f;
    const float z_min = near_mm;

    for (int by = 0; by < bev_height; ++by) {
        for (int bx = 0; bx < bev_width; ++bx) {
            int bi = index2d(by, bx, bev_width);
            float ground_x = x_min + (static_cast<float>(bx) / std::max(1, bev_width - 1)) * world_width_mm;
            float gz = z_min + (1.0f - static_cast<float>(by) / std::max(1, bev_height - 1)) * world_depth_mm;
            ground_z[bi] = gz;

            float world_y = camera_height_mm;
            float cam_x = ground_x;
            float cam_y = pitch_cos * world_y - pitch_sin * gz;
            float cam_z = pitch_sin * world_y + pitch_cos * gz;
            if (cam_z <= 1.0e-6f) {
                continue;
            }

            float image_x = fx * cam_x / cam_z + cx;
            float image_y = fy * cam_y / cam_z + cy;
            if (image_x < 0.0f || image_x >= image_width || image_y < 0.0f || image_y >= image_height) {
                continue;
            }

            int sx = std::clamp(static_cast<int>(std::lround(image_x)), 0, image_width - 1);
            int sy = std::clamp(static_cast<int>(std::lround(image_y)), 0, image_height - 1);
            observed[bi] = 1;
            if (floor_mask.at(sy, sx)) {
                traversable[bi] = 1;
            } else {
                obstacle_candidate[bi] = 1;
            }
        }
    }

    for (const auto& component : connected_components(obstacle_candidate, bev_height, bev_width)) {
        if (static_cast<int>(component.size()) < obstacle_min_area_px) {
            continue;
        }
        float nearest_z = std::numeric_limits<float>::max();
        for (int bi : component) {
            nearest_z = std::min(nearest_z, ground_z[bi]);
        }
        float keep_z = nearest_z + obstacle_near_keep_mm;
        for (int bi : component) {
            if (ground_z[bi] <= keep_z) {
                obstacle[bi] = 1;
            } else {
                traversable[bi] = 1;
            }
        }
    }

    return py::make_tuple(
        bool_array_from_vector(traversable, bev_height, bev_width),
        bool_array_from_vector(obstacle, bev_height, bev_width),
        bool_array_from_vector(observed, bev_height, bev_width));
}

py::list rollout_candidates(
    py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> obstacle_mask_input,
    py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> observed_mask_input,
    py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> traversable_mask_input,
    float world_width_mm,
    float world_depth_mm,
    float near_mm,
    float target_x_mm,
    float target_z_mm,
    float horizon_mm,
    float planner_near_mm,
    int sample_count,
    int candidate_count,
    float max_curvature,
    float vehicle_half_width_mm,
    float safety_margin_mm,
    float side_region_outer_width_mm,
    float obstacle_weight,
    float clearance_weight,
    float target_weight,
    float unknown_weight,
    float traversable_weight,
    float curvature_weight,
    float progress_weight,
    float smoothness_weight,
    float min_clearance_mm) {
    Array2D obstacle_mask(std::move(obstacle_mask_input));
    Array2D observed_mask(std::move(observed_mask_input));
    Array2D traversable_mask(std::move(traversable_mask_input));
    if (observed_mask.height != obstacle_mask.height || observed_mask.width != obstacle_mask.width ||
        traversable_mask.height != obstacle_mask.height || traversable_mask.width != obstacle_mask.width) {
        throw std::runtime_error("planner masks must have the same shape");
    }

    const int height = obstacle_mask.height;
    const int width = obstacle_mask.width;
    const int samples = std::max(4, sample_count);
    const int candidates = std::max(3, candidate_count);
    const float mm_per_px = average_mm_per_px(height, width, world_width_mm, world_depth_mm);
    std::vector<std::uint8_t> inflated = inflate_obstacles(
        obstacle_mask, world_width_mm, world_depth_mm, vehicle_half_width_mm, safety_margin_mm);
    std::vector<std::pair<int, int>> obstacle_points = obstacle_points_from_mask(inflated, height, width);

    py::list output;
    for (int candidate_index = 0; candidate_index < candidates; ++candidate_index) {
        float t = candidates == 1 ? 0.0f : static_cast<float>(candidate_index) / static_cast<float>(candidates - 1);
        float curvature = -max_curvature + 2.0f * max_curvature * t;

        py::array_t<float> points_mm({samples, 2});
        py::array_t<int> points_px({samples, 2});
        auto mm = points_mm.mutable_unchecked<2>();
        auto px = points_px.mutable_unchecked<2>();

        int blocked_count = 0;
        int observed_count = 0;
        int traversable_count = 0;
        bool valid = true;
        float min_clearance = std::numeric_limits<float>::max();
        float end_x = 0.0f;
        float end_z = 0.0f;

        for (int sample_index = 0; sample_index < samples; ++sample_index) {
            float sample_t = samples == 1 ? 0.0f : static_cast<float>(sample_index) / static_cast<float>(samples - 1);
            float z = planner_near_mm + (horizon_mm - planner_near_mm) * sample_t;
            float x = 0.5f * curvature * z * z;
            end_x = x;
            end_z = z;

            float px_f = (x + world_width_mm * 0.5f) / std::max(1.0f, world_width_mm) * static_cast<float>(width - 1);
            float py_f = (1.0f - (z - near_mm) / std::max(1.0f, world_depth_mm)) * static_cast<float>(height - 1);
            int ix = static_cast<int>(std::lround(px_f));
            int iy = static_cast<int>(std::lround(py_f));
            if (ix < 0 || ix >= width || iy < 0 || iy >= height) {
                valid = false;
            }
            ix = std::clamp(ix, 0, width - 1);
            iy = std::clamp(iy, 0, height - 1);
            int mask_index = index2d(iy, ix, width);

            blocked_count += inflated[mask_index] ? 1 : 0;
            observed_count += observed_mask.at(iy, ix) ? 1 : 0;
            traversable_count += traversable_mask.at(iy, ix) ? 1 : 0;
            min_clearance = std::min(min_clearance, clearance_px_to_obstacles(ix, iy, obstacle_points) * mm_per_px);

            mm(sample_index, 0) = x;
            mm(sample_index, 1) = z;
            px(sample_index, 0) = ix;
            px(sample_index, 1) = iy;
        }

        float obstacle_ratio = static_cast<float>(blocked_count) / static_cast<float>(samples);
        float unknown_ratio = 1.0f - static_cast<float>(observed_count) / static_cast<float>(samples);
        float traversable_ratio = static_cast<float>(traversable_count) / static_cast<float>(samples);
        float target_error = std::abs(end_x - target_x_mm) / std::max(1.0f, side_region_outer_width_mm);
        float clearance_cost = std::max(0.0f, min_clearance_mm - min_clearance) / std::max(1.0f, min_clearance_mm);
        float progress_cost = std::max(0.0f, target_z_mm - end_z) / std::max(1.0f, target_z_mm);
        float curvature_cost = std::abs(curvature) / std::max(1.0e-6f, max_curvature);
        float smoothness_cost = (curvature * curvature) / std::max(1.0e-12f, max_curvature * max_curvature);
        float cost = obstacle_weight * obstacle_ratio + clearance_weight * clearance_cost + target_weight * target_error +
                     unknown_weight * unknown_ratio + traversable_weight * (1.0f - traversable_ratio) +
                     curvature_weight * curvature_cost + progress_weight * progress_cost + smoothness_weight * smoothness_cost;
        if (!valid) {
            cost += 100.0f;
        }

        py::dict item;
        item["index"] = candidate_index;
        item["curvature"] = curvature;
        item["points_mm"] = points_mm;
        item["points_px"] = points_px;
        item["cost"] = cost;
        item["blocked"] = obstacle_ratio > 0.0f;
        item["obstacle_ratio"] = obstacle_ratio;
        item["unknown_ratio"] = unknown_ratio;
        item["traversable_ratio"] = traversable_ratio;
        item["min_clearance_mm"] = min_clearance;
        output.append(std::move(item));
    }
    return output;
}

PYBIND11_MODULE(automotive_tank_native, module) {
    module.doc() = "Native BEV and local-planning kernels for Automotive Tank";
    module.def("build_bev_masks", &build_bev_masks, py::arg("floor_mask"), py::arg("bev_height"), py::arg("bev_width"),
               py::arg("fx"), py::arg("fy"), py::arg("cx"), py::arg("cy"), py::arg("pitch_sin"),
               py::arg("pitch_cos"), py::arg("camera_height_mm"), py::arg("world_width_mm"),
               py::arg("world_depth_mm"), py::arg("near_mm"), py::arg("obstacle_near_keep_mm"),
               py::arg("obstacle_min_area_px"));
    module.def("rollout_candidates", &rollout_candidates, py::arg("obstacle_mask"), py::arg("observed_mask"),
               py::arg("traversable_mask"), py::arg("world_width_mm"), py::arg("world_depth_mm"),
               py::arg("near_mm"), py::arg("target_x_mm"), py::arg("target_z_mm"), py::arg("horizon_mm"),
               py::arg("planner_near_mm"), py::arg("sample_count"), py::arg("candidate_count"),
               py::arg("max_curvature"), py::arg("vehicle_half_width_mm"), py::arg("safety_margin_mm"),
               py::arg("side_region_outer_width_mm"), py::arg("obstacle_weight"), py::arg("clearance_weight"),
               py::arg("target_weight"), py::arg("unknown_weight"), py::arg("traversable_weight"),
               py::arg("curvature_weight"), py::arg("progress_weight"), py::arg("smoothness_weight"),
               py::arg("min_clearance_mm"));
}
