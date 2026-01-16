import open3d as o3d
import jittor as jt
import numpy as np
import mcubes
import os
import argparse
from plyfile import PlyData, PlyElement
from jnerf.runner import Runner
from jnerf.utils.config import init_cfg
import time
from tqdm import tqdm
def mesh():
    parser = argparse.ArgumentParser(description="Jittor Object Detection Training")
    parser.add_argument(
        "--config-file",
        default="",
        metavar="FILE",
        help="path to config file",
        type=str,
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=512,
        help="resolution of space division"
    )
    parser.add_argument(
        "--mcube_smooth",
        type=bool,
        default=False,
        help="use pymcube.smooth function"
    )
    args = parser.parse_args()
    print(args)
    if args.config_file:
        init_cfg(args.config_file)
    runner = Runner()
    runner.load_ckpt(runner.ckpt_path)
    mesh_dir = runner.save_path
    aabb_scale = runner.dataset["train"].aabb_scale
    N = args.resolution
    xmin, xmax = 0, 1
    ymin, ymax = 0, 1
    zmin, zmax = 0, 1
    xyz_chunk = 512*512*512
    step = max(min(xyz_chunk//(N*N),N),1)
    assert N%step==0
    rgbsigmas=[]
    y = jt.linspace(ymin, ymax, N)
    z = jt.linspace(zmin, zmax, N)
    for k in range(0,N,step):
        rg = (xmax-xmin)/(N-1)
        start = xmin+rg*k
        end = xmin+rg*(k+step-1)
        x = jt.linspace(start, end, step)
        xyz = jt.stack(jt.meshgrid(x, y, z), -1).reshape(-1, 3)
        xyz_ = xyz
        dir_ = jt.zeros_like(xyz_)
        with jt.no_grad():
            B = xyz_.shape[0]
            out_chunks = []
            for i in range(0, B, runner.n_rays_per_batch*128):
                pos=xyz_[i:i + runner.n_rays_per_batch*128]
                dir=dir_[i:i + runner.n_rays_per_batch*128]
                out_chunks += [runner.model(pos, dir)[:,-1]]
            jt.sync_all(True)
            out_chunks = jt.concat(out_chunks,0)
            sigma0 = jt.maximum(out_chunks,0).int()
            rgbsigmas.append(sigma0.numpy())
            jt.sync_all(True)
            jt.gc()
    sigma = np.concatenate(rgbsigmas,0)
    sigma = sigma.reshape(N, N, N)
    if args.mcube_smooth:
        sigma = mcubes.smooth(sigma)
        vertices, triangles = mcubes.marching_cubes(sigma, 0)
    else:
        vertices, triangles = mcubes.marching_cubes(sigma, 0.5)

    vertices_ = (vertices/N).astype(np.float32)
    x_ = (ymax - ymin) * vertices_[:, 1] + ymin
    y_ = (xmax - xmin) * vertices_[:, 0] + xmin
    vertices_[:, 0] = x_
    vertices_[:, 1] = y_
    vertices_[:, 2] = (zmax - zmin) * vertices_[:, 2] + zmin
    vertices_.dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4')]
    face = np.empty(len(triangles), dtype=[('vertex_indices', 'i4', (3,))])
    face['vertex_indices'] = triangles
    PlyData([PlyElement.describe(vertices_[:, 0], 'vertex'),
             PlyElement.describe(face, 'face')]).write(os.path.join(mesh_dir, f'{"mesh-origin"}.ply'))
    print("mesh origin generated mesh-origin.ply")
    mesh = o3d.io.read_triangle_mesh(os.path.join(mesh_dir, f'{"mesh-origin"}.ply'))
    idxs, count, _ = mesh.cluster_connected_triangles()
    max_cluster_idx = np.argmax(count)
    triangles_to_remove = [i for i in range(len(face)) if idxs[i] != max_cluster_idx]
    mesh.remove_triangles_by_index(triangles_to_remove)
    mesh.remove_unreferenced_vertices()
    face = np.empty(len(mesh.triangles), dtype=[('vertex_indices', 'i4', (3,))])
    face['vertex_indices'] = mesh.triangles
    vertices_ = np.asarray(mesh.vertices).astype(np.float32)
    vertices_.dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4')]
    # PlyData([PlyElement.describe(vertices_[:, 0], 'vertex'), 
    #         PlyElement.describe(face, 'face')]).write(os.path.join(mesh_dir, f'{"mesh-denoise"}.ply'))
    # print("mesh denoise generated mesh-denoise.ply")
    vertices_ = np.asarray(mesh.vertices).astype(np.float32)
    mesh.compute_vertex_normals()
    dir_ = np.asarray(mesh.vertex_normals)

    x_ = vertices_[:, 1].copy()
    y_ = vertices_[:, 0].copy()
    vertices_[:, 0] = x_
    vertices_[:, 1] = y_

    x_ = dir_[:, 1].copy()
    y_ = dir_[:, 0].copy()
    dir_[:, 0] = x_
    dir_[:, 1] = y_

    dir_ = jt.array(dir_)
    vertices_ = jt.array(vertices_)
    rays_o_total = vertices_ - dir_ * 0.2
    rays_o_total = (rays_o_total-0.5)*aabb_scale+0.5
    W, H = runner.image_resolutions
    W = int(W)
    H = int(H)
    fake_img_ids = jt.zeros([H*W], 'int32')
    N_vertices = len(vertices_)
    img = []
    alpha = []
    for start in tqdm(range(0, N_vertices, runner.n_rays_per_batch)):
        with jt.no_grad():
            end = start + runner.n_rays_per_batch
            rays_o = rays_o_total[start:end]
            rays_d = dir_[start:end]
            pos, dir = runner.sampler.sample(fake_img_ids, rays_o, rays_d)
            network_outputs = runner.model(pos, dir)
            rgb, a = runner.sampler.rays2rgb(network_outputs, inference=True)
            img += [rgb.numpy()]
            alpha += [a.numpy()]
            jt.gc()
    img = np.concatenate(img, 0)
    alpha = np.concatenate(alpha, 0)
    img = img + np.array(runner.background_color)*(1 - alpha)
    img = (img*255+0.5).clip(0, 255).astype('uint8')
    img.dtype = [('red', 'u1'), ('green', 'u1'), ('blue', 'u1')]
    vertices_ = np.asarray(vertices_)
    vertices_.dtype = [('x', 'f4'), ('y', 'f4'), ('z', 'f4')]
    vertex_all = np.empty(N_vertices, vertices_.dtype.descr+img.dtype.descr)
    for prop in vertices_.dtype.names:
        vertex_all[prop] = vertices_[prop][:, 0]
    for prop in img.dtype.names:
        vertex_all[prop] = img[prop][:, 0]
    face = np.empty(len(mesh.triangles), dtype=[('vertex_indices', 'i4', (3,))])
    face['vertex_indices'] = mesh.triangles
    PlyData([PlyElement.describe(vertex_all, 'vertex'),
             PlyElement.describe(face, 'face')]).write(os.path.join(mesh_dir, f'{"mesh-color"}.ply'))
    print("mesh color generated mesh-color.ply")
    
    # 保存OBJ格式
    save_obj(mesh_dir, vertices_, mesh.triangles, img)
    print("mesh OBJ files generated mesh-color.obj and mesh-color.mtl")


def save_obj(output_dir, vertices, triangles, vertex_colors):
    """
    保存网格为OBJ格式，包括顶点颜色
    
    Args:
        output_dir: 输出目录
        vertices: 顶点坐标 numpy数组，shape为(N, 3)
        triangles: 三角形索引，shape为(M, 3)
        vertex_colors: 顶点颜色，shape为(N, 3)，值范围0-255
    """
    obj_path = os.path.join(output_dir, "mesh-color.obj")
    mtl_path = os.path.join(output_dir, "mesh-color.mtl")
    
    # 将vertices从dtype转换为普通numpy数组
    if hasattr(vertices, 'dtype') and len(vertices.dtype) > 1:
        # 如果是结构化数组，提取x,y,z
        vertices_array = np.zeros((len(vertices), 3), dtype=np.float32)
        vertices_array[:, 0] = vertices['x'][:, 0] if len(vertices['x'].shape) > 1 else vertices['x']
        vertices_array[:, 1] = vertices['y'][:, 0] if len(vertices['y'].shape) > 1 else vertices['y']
        vertices_array[:, 2] = vertices['z'][:, 0] if len(vertices['z'].shape) > 1 else vertices['z']
    else:
        vertices_array = vertices
    
    # 提取颜色信息
    if hasattr(vertex_colors, 'dtype') and len(vertex_colors.dtype) > 1:
        # 如果是结构化数组
        colors_array = np.zeros((len(vertex_colors), 3), dtype=np.uint8)
        colors_array[:, 0] = vertex_colors['red'][:, 0] if len(vertex_colors['red'].shape) > 1 else vertex_colors['red']
        colors_array[:, 1] = vertex_colors['green'][:, 0] if len(vertex_colors['green'].shape) > 1 else vertex_colors['green']
        colors_array[:, 2] = vertex_colors['blue'][:, 0] if len(vertex_colors['blue'].shape) > 1 else vertex_colors['blue']
    else:
        colors_array = vertex_colors
    
    # 归一化颜色到0-1范围
    colors_normalized = colors_array.astype(np.float32) / 255.0
    
    # 写入MTL文件
    with open(mtl_path, 'w') as f:
        f.write("# Material file for mesh-color.obj\n")
        f.write("newmtl vertex_color\n")
        f.write("Ka 1.0 1.0 1.0\n")
        f.write("Kd 0.8 0.8 0.8\n")
        f.write("Ks 0.0 0.0 0.0\n")
        f.write("d 1.0\n")
        f.write("illum 2\n")
    
    # 写入OBJ文件
    with open(obj_path, 'w') as f:
        f.write("# OBJ file generated by JNeRF\n")
        f.write(f"mtllib mesh-color.mtl\n\n")
        
        # 写入顶点坐标和颜色
        f.write("# Vertices with colors\n")
        for i in range(len(vertices_array)):
            v = vertices_array[i]
            c = colors_normalized[i]
            # OBJ格式: v x y z [r g b]
            f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f} {c[0]:.6f} {c[1]:.6f} {c[2]:.6f}\n")
        
        f.write("\n")
        f.write("# Faces\n")
        f.write("usemtl vertex_color\n")
        
        # 写入面片（OBJ索引从1开始）
        triangles_array = np.asarray(triangles)
        for tri in triangles_array:
            f.write(f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n")
    
    print(f"OBJ file saved to: {obj_path}")
    print(f"MTL file saved to: {mtl_path}")


if __name__ == "__main__":
    mesh()