graph = {
    'A': ['B', 'C'],
    'B': ['D', 'E'],
    'C': ['F', 'G'],
    'D': ['H'],
    'E': ['I'],
    'F': [],
    'G': [],
    'H': [],
    'I': []
}

from collections import deque

def bfs(graph, start_node):
    visited = []
    queue = deque([start_node])

    print("BFS Traversal:")

    while queue:
        node = queue.popleft()

        if node not in visited:
            print(node, end=" ")
            visited.append(node)

            if node == 'G':  # Early stop if goal is found
                print("\nGoal node 'G' reached!")
                break

            for neighbor in graph[node]:
                if neighbor not in visited:
                    queue.append(neighbor)

# User input
start_node = input("Enter starting node (e.g., 'A'): ")
bfs(graph, start_node)