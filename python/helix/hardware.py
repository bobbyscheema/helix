"""Portable environment report; safe when NVIDIA tools or PyTorch are absent."""
import json
import platform
import shutil
import subprocess


def command(args):
    if not shutil.which(args[0]):
        return None
    try:
        result = subprocess.run(args, capture_output=True, text=True, timeout=10, check=False)
        return result.stdout.strip() if result.returncode == 0 else result.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return str(exc)


def inspect_hardware():
    report = {'os': platform.platform(), 'machine': platform.machine(),
              'python': platform.python_version(),
              'compiler': command(['c++', '--version']),
              'cmake': command(['cmake', '--version']),
              'cuda_toolkit': command(['nvcc', '--version']),
              'nvidia_driver': command(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'])}
    if platform.system() == 'Darwin':
        report['cpu'] = command(['sysctl', '-n', 'machdep.cpu.brand_string'])
        memory = command(['sysctl', '-n', 'hw.memsize'])
        report['memory_bytes'] = int(memory) if memory and memory.isdigit() else None
        report['vm_stat'] = command(['vm_stat'])
    elif platform.system() == 'Linux':
        try:
            with open('/proc/meminfo') as f:
                report['memory'] = {line.split(':')[0]: line.split(':')[1].strip() for line in f
                                    if line.startswith(('MemTotal:', 'MemAvailable:'))}
        except OSError:
            report['memory'] = None
    try:
        import torch
        report.update(torch_version=torch.__version__, torch_cuda_build=torch.version.cuda,
                      cuda_available=torch.cuda.is_available(), mps_available=torch.backends.mps.is_available())
        report['cuda_devices'] = [
            {'name': torch.cuda.get_device_name(i), 'capability': torch.cuda.get_device_capability(i),
             'total_memory_bytes': torch.cuda.get_device_properties(i).total_memory}
            for i in range(torch.cuda.device_count())]
    except ImportError:
        report['torch_version'] = None
    return report


def main():
    print(json.dumps(inspect_hardware(), indent=2))


if __name__ == '__main__':
    main()
