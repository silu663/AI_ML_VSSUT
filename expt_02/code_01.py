import heapq

# Graph represented as adjacency list
graph = {
    'A': {'B': 2, 'F': 3},
    'B': {'A': 2, 'C': 4, 'D': 2},
    'C': {'B': 4, 'D': 1, 'E': 5},
    'D': {'B': 2, 'C': 1, 'E': 8},
    'E': {'C': 5, 'D': 8, 'J': 5},
    'F': {'A': 3, 'G': 1, 'H': 7},
    'G': {'F': 1, 'I': 3},
    'H': {'F': 7, 'I': 3},
    'I': {'G': 3, 'H': 3, 'J': 3},
    'J': {'E': 5, 'I': 3}
}

# Heuristic values
heuristic = {
    'A': 10,
    'B': 8,
    'C': 3,
    'D': 7,
    'E': 5,
    'F': 6,
    'G': 1,
    'H': 3,
    'I': 2,
    'J': 0
}

def a_star(graph, start, goal):
    open_list = []
    heapq.heappush(open_list, (heuristic[start], start))

    g_cost = {node: float('inf') for node in graph}
    g_cost[start] = 0

    parent = {start: None}
    closed = set()

    while open_list:
        f, current = heapq.heappop(open_list)

        if current in closed:
            continue

        print("\nCurrent Node:", current)
        closed.add(current)

        if current == goal:
            path = []
            while current:
                path.append(current)
                current = parent[current]
            path.reverse()
            return path, g_cost[goal]

        for neighbor, cost in graph[current].items():
            if neighbor in closed:
                continue

            new_g = g_cost[current] + cost

            if new_g < g_cost[neighbor]:
                g_cost[neighbor] = new_g
                parent[neighbor] = current
                f_cost = new_g + heuristic[neighbor]
                heapq.heappush(open_list, (f_cost, neighbor))

                print(
                    f"Node={neighbor}, "
                    f"g={new_g}, "
                    f"h={heuristic[neighbor]}, "
                    f"f={f_cost}"
                )

    return None, float('inf')


# Main Program
start = 'A'
goal = 'J'

path, cost = a_star(graph, start, goal)

print("\nShortest Path:", " -> ".join(path))
print("Total Cost:", cost)