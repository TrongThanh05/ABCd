"""
GORT - GLS (Guided Local Search) Solver cho CVRP-TW
Bản sửa đổi: Đọc dữ liệu từ Benchmark chuẩn và Trực quan hóa kết quả.
Dựa theo paper: "Learning to Solve Vehicle Routing Problems with Time Windows through Joint Attention"
"""

import numpy as np
import time
import matplotlib.pyplot as plt
from ortools.constraint_solver import routing_enums_pb2
from ortools.constraint_solver import pywrapcp

# ──────────────────────────────────────────────
# 1. DATA LOADING (Đọc từ file benchmark chuẩn)
# ──────────────────────────────────────────────

def load_cvrptw_benchmark(filepath: str, tw_mode: str = "TW1", max_instances: int = 10) -> list:
    """
    Đọc dữ liệu benchmark từ file text, đảm bảo đồng nhất đầu vào giữa các thuật toán.
    """
    instances = {}
    
    if "n20" in filepath:
        capacity = 500
        n_cust = 20
    elif "n50" in filepath:
        capacity = 750
        n_cust = 50
    else:
        capacity = 1000
        n_cust = 100

    try:
        with open(filepath, 'r') as f:
            for line in f:
                if line.startswith('#') or not line.strip():
                    continue
                parts = line.split()
                inst_id = int(parts[0])
                
                # Giới hạn số lượng instance chạy để tiết kiệm thời gian test
                if inst_id >= max_instances:
                    break
                
                node_id = int(parts[1])
                x, y = float(parts[2]), float(parts[3])
                demand = int(parts[4])
                
                # Đọc giới hạn thời gian (TW) theo chế độ yêu cầu
                if tw_mode == "TW1":
                    tw_a, tw_b = float(parts[5]), float(parts[6])
                elif tw_mode == "TW2":
                    tw_a, tw_b = float(parts[7]), float(parts[8])
                elif tw_mode == "TW3":
                    tw_a, tw_b = float(parts[9]), float(parts[10])
                else:
                    raise ValueError("tw_mode phải là 'TW1', 'TW2', hoặc 'TW3'")
                    
                service = float(parts[11])
                
                if inst_id not in instances:
                    instances[inst_id] = {
                        "instance_id": inst_id,
                        "n_customers": n_cust,
                        "capacity": capacity,
                        "coords": [],
                        "demands": [],
                        "tw_start": [],
                        "tw_end": [],
                        "service_time": 10, # Service duration thường cố định là 10
                        "horizon": (0, 1000)
                    }
                
                instances[inst_id]["coords"].append([x, y])
                instances[inst_id]["demands"].append(demand)
                instances[inst_id]["tw_start"].append(tw_a)
                instances[inst_id]["tw_end"].append(tw_b)
    except FileNotFoundError:
        print(f"Không tìm thấy file {filepath}. Bỏ qua...")
        return []

    # Chuyển đổi định dạng lists về mảng Numpy giống kiến trúc code cũ
    for inst in instances.values():
        inst["coords"] = np.array(inst["coords"])
        inst["demands"] = np.array(inst["demands"])
        inst["tw_start"] = np.array(inst["tw_start"])
        inst["tw_end"] = np.array(inst["tw_end"])

    return list(instances.values())


# ──────────────────────────────────────────────
# 2. OR-TOOLS DATA MODEL
# ──────────────────────────────────────────────
SCALE = 100  # Scale x100 và round về int như paper mô tả

def build_data_model(instance: dict) -> dict:
    coords = instance["coords"]
    n = len(coords)

    time_matrix = np.zeros((n, n), dtype=int)
    for i in range(n):
        for j in range(n):
            dist = np.linalg.norm(coords[i] - coords[j])
            time_matrix[i][j] = int(round(dist * SCALE))

    demands     = instance["demands"].astype(int).tolist()
    tw_start    = [int(round(t * SCALE)) for t in instance["tw_start"]]
    tw_end      = [int(round(t * SCALE)) for t in instance["tw_end"]]
    service_time = int(instance["service_time"] * SCALE)
    capacity    = int(instance["capacity"])
    num_vehicles = instance["n_customers"]

    return {
        "time_matrix": time_matrix.tolist(),
        "demands": demands,
        "vehicle_capacities": [capacity] * num_vehicles,
        "num_vehicles": num_vehicles,
        "depot": 0,
        "time_windows": list(zip(tw_start, tw_end)),
        "service_time": service_time,
    }

# ──────────────────────────────────────────────
# 3. OR-TOOLS SOLVER
# ──────────────────────────────────────────────
def solve_cvrptw_gls(instance: dict, time_limit_seconds: int = 8, max_retries: int = 3) -> dict:
    data = build_data_model(instance)
    current_limit = time_limit_seconds
    t_total_start = time.time()

    for attempt in range(max_retries):
        result = _run_gls(data, instance, current_limit)
        if result["status"] == "SOLUTION_FOUND":
            result["time_seconds"] = time.time() - t_total_start
            return result
        current_limit *= 2

    return {"status": "NO_SOLUTION", "mode": "GLS", "time_seconds": time.time() - t_total_start}


def _run_gls(data: dict, instance: dict, time_limit_seconds: int) -> dict:
    manager = pywrapcp.RoutingIndexManager(len(data["time_matrix"]), data["num_vehicles"], data["depot"])
    routing = pywrapcp.RoutingModel(manager)

    def time_callback(from_index, to_index):
        from_node = manager.IndexToNode(from_index)
        to_node   = manager.IndexToNode(to_index)
        # Chỉ cộng thời gian service nếu trạm đến không phải Depot
        serv_time = data["service_time"] if to_node != data["depot"] else 0
        return data["time_matrix"][from_node][to_node] + serv_time

    transit_callback_index = routing.RegisterTransitCallback(time_callback)
    routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    horizon_scaled = int(instance["horizon"][1] * SCALE)
    routing.AddDimension(
        transit_callback_index,
        horizon_scaled,
        horizon_scaled,
        False,
        "Time",
    )
    time_dimension = routing.GetDimensionOrDie("Time")

    for node_idx in range(len(data["time_windows"])):
        index = manager.NodeToIndex(node_idx)
        tw_s, tw_e = data["time_windows"][node_idx]
        time_dimension.CumulVar(index).SetRange(tw_s, tw_e)

    for v in range(data["num_vehicles"]):
        start_idx = routing.Start(v)
        end_idx   = routing.End(v)
        depot_tw  = data["time_windows"][data["depot"]]
        time_dimension.CumulVar(start_idx).SetRange(*depot_tw)
        time_dimension.CumulVar(end_idx).SetRange(*depot_tw)
        routing.AddVariableMinimizedByFinalizer(time_dimension.CumulVar(start_idx))
        routing.AddVariableMinimizedByFinalizer(time_dimension.CumulVar(end_idx))

    def demand_callback(from_index):
        from_node = manager.IndexToNode(from_index)
        return data["demands"][from_node]

    demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,
        data["vehicle_capacities"],
        True,
        "Capacity",
    )

    search_params = pywrapcp.DefaultRoutingSearchParameters()
    search_params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PARALLEL_CHEAPEST_INSERTION
    search_params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    search_params.time_limit.seconds = time_limit_seconds
    search_params.log_search = False

    t_start = time.time()
    solution = routing.SolveWithParameters(search_params)
    t_elapsed = time.time() - t_start

    return _extract_solution(routing, manager, solution, data, instance, t_elapsed, "GLS")


def _extract_solution(routing, manager, solution, data, instance, t_elapsed, mode):
    if solution is None:
        return {"status": "NO_SOLUTION", "mode": mode, "time": t_elapsed}

    coords       = instance["coords"]
    tw_start_raw = instance["tw_start"]
    service_time = instance["service_time"]

    routes = []
    total_cost = 0.0
    num_vehicles_used = 0

    for v in range(data["num_vehicles"]):
        index = routing.Start(v)
        route_nodes = []
        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            route_nodes.append(node)
            index = solution.Value(routing.NextVar(index))
        route_nodes.append(manager.IndexToNode(index))

        customers = [n for n in route_nodes if n != 0]
        if not customers:
            continue

        num_vehicles_used += 1

        current_time = tw_start_raw[0]
        prev_node = 0
        for node in customers:
            travel = np.linalg.norm(coords[node] - coords[prev_node])
            # Tới điểm node, đợi nếu tới quá sớm
            current_time = max(current_time + travel, tw_start_raw[node])
            current_time += service_time
            prev_node = node

        travel_back = np.linalg.norm(coords[0] - coords[prev_node])
        current_time += travel_back

        total_cost += current_time
        routes.append(customers)

    return {
        "status": "SOLUTION_FOUND",
        "mode": mode,
        "routes": routes,
        "num_vehicles": num_vehicles_used,
        "cost": total_cost,
        "time_seconds": t_elapsed,
    }


# ──────────────────────────────────────────────
# 4. REPORT & VISUALIZATION (Giống Bảng 1 Paper)
# ──────────────────────────────────────────────
def plot_results(results: dict):
    """
    Vẽ biểu đồ so sánh Cost, Thời gian và Số lượng xe theo N và chế độ TW.
    """
    sizes = list(results.keys())
    tw_modes = ["TW1", "TW2", "TW3"]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('GORT-GLS Evaluation Results (CVRP-TW)', fontsize=16)

    metrics = ['mean_cost', 'mean_veh', 'mean_time']
    titles = ['Mean Total Cost', 'Mean Number of Vehicles', 'Mean Runtime (s)']
    
    for i, metric in enumerate(metrics):
        ax = axes[i]
        x = np.arange(len(tw_modes))
        width = 0.35

        for j, size in enumerate(sizes):
            vals = [results[size][tw][metric] for tw in tw_modes]
            offset = width/2 if j == 0 else -width/2
            ax.bar(x - offset, vals, width, label=f'N={size}')

        ax.set_title(titles[i])
        ax.set_xticks(x)
        ax.set_xticklabels(tw_modes)
        ax.legend()
        ax.grid(axis='y', linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.savefig('gort_cvrptw_results.png', dpi=300)
    print("\n[*] Đã lưu biểu đồ kết quả vào file 'gort_cvrptw_results.png'")
    plt.show()


if __name__ == "__main__":
    print("=" * 65)
    print("  GORT - GLS Solver cho CVRP-TW (Benchmark Evaluation)")
    print("  Đánh giá theo Table 1 (Falkner & Schmidt-Thieme 2020)")
    print("=" * 65)

    # 1. Cấu hình kiểm thử (Để tiết kiệm thời gian, hiện mình đang lấy mẫu 5 instances đầu tiên)
    files = {"20": "vrptw_n20_fixed.txt", "50": "vrptw_n50_fixed.txt"}
    tw_modes = ["TW1", "TW2", "TW3"]
    num_eval_instances = 5  # Khi muốn chạy thật toàn bộ hãy chỉnh lại thành 100 hoặc 1000
    time_limit = 8 # Giây theo paper

    # 2. Dict lưu kết quả vẽ biểu đồ: results[size][tw_mode] = {mean_cost, mean_veh, mean_time}
    results = {n: {tw: {} for tw in tw_modes} for n in files.keys()}

    print(f"\n{'-'*65}")
    print(f"{'Size':<6} | {'TW Mode':<8} | {'Avg Cost':<10} | {'Avg Veh':<8} | {'Avg Time(s)':<10}")
    print(f"{'-'*65}")

    for n_str, filepath in files.items():
        for tw in tw_modes:
            # Load data chung định dạng với các thuật toán khác
            instances = load_cvrptw_benchmark(filepath, tw_mode=tw, max_instances=num_eval_instances)
            if not instances:
                continue

            costs, vehicles, times = [], [], []

            for inst in instances:
                res = solve_cvrptw_gls(inst, time_limit_seconds=time_limit, max_retries=2)
                if res["status"] == "SOLUTION_FOUND":
                    costs.append(res["cost"])
                    vehicles.append(res["num_vehicles"])
                    times.append(res["time_seconds"])

            # Thống kê kết quả trung bình (Mean) giống cách hiển thị ở Bảng 1 trong Paper
            if costs:
                mean_cost = np.mean(costs)
                mean_veh  = np.mean(vehicles)
                mean_time = np.mean(times)
            else:
                mean_cost = mean_veh = mean_time = 0.0
            
            results[n_str][tw] = {
                "mean_cost": mean_cost,
                "mean_veh": mean_veh,
                "mean_time": mean_time
            }

            print(f"N={n_str:<4} | {tw:<8} | {mean_cost:<10.2f} | {mean_veh:<8.2f} | {mean_time:<10.3f}")

    print(f"{'-'*65}")
    
    # 3. Trực quan hóa
    plot_results(results)