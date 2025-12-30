import open3d as o3d
import numpy as np


def pcd_visualize(points, features, points2=None, features2=None, highlight=None):
        
    points, features = points.cpu().numpy(), features.cpu().numpy()
    pcd1 = o3d.geometry.PointCloud()
    pcd1.points = o3d.utility.Vector3dVector(points)
    pcd1.colors = o3d.utility.Vector3dVector(features)
    if points2 is not None:
        points2, features2 = points2.cpu().numpy(), features2.cpu().numpy()    
        pcd2 = o3d.geometry.PointCloud()
        pcd2.points = o3d.utility.Vector3dVector(points2)
        pcd2.colors = o3d.utility.Vector3dVector(features2)

    # o3d.visualization.draw_geometries([pcd])
    vis1 = o3d.visualization.Visualizer()
    vis1.create_window(window_name="raw pointcloud", width=800, height=600)
    vis1.add_geometry(pcd1)

    if highlight is not None:
        highlight_sphere = o3d.geometry.TriangleMesh.create_sphere(radius=0.02)  
        highlight_sphere.translate(highlight.cpu().numpy())  
        highlight_sphere.paint_uniform_color([1, 0, 0])  
        vis1.add_geometry(highlight_sphere)
    if points2 is not None:
        vis2 = o3d.visualization.Visualizer()
        vis2.create_window(window_name="changed pointcloud", width=800, height=600)
        vis2.add_geometry(pcd2)

    while True:
        vis1.update_geometry(pcd1)
        if points2 is not None:
            vis2.update_geometry(pcd2)
        
        if not vis1.poll_events():
            break
        
        vis1.update_renderer()
        if points2 is not None:
            vis2.update_renderer()

    vis1.destroy_window()
    if points2 is not None:
        vis2.destroy_window()






