import argparse
from .core import load_project, resolve, Store


def main():
    parser = argparse.ArgumentParser(description='Nuclear segmentation curator')
    sub = parser.add_subparsers(dest='command', required=True)
    demo = sub.add_parser('demo', help='Generate a synthetic project in a new directory')
    demo.add_argument('directory')
    for name in ('open', 'validate', 'export'):
        p = sub.add_parser(name)
        p.add_argument('project')
        if name == 'export':
            p.add_argument('destination', help='New directory (must not exist)')
    args = parser.parse_args()
    try:
        if args.command == 'demo':
            from .demo import create_demo
            print(create_demo(args.directory))
            return
        from .images import Images
        cfg, rows = load_project(args.project)
        images = Images(cfg)
        for row in rows:
            images.validate(row)
        if args.command == 'validate':
            print(f'Validated {len(rows)} detections and source dimensions')
            return
        store = Store(resolve(cfg, cfg['database']), cfg, rows)
        try:
            if args.command == 'open':
                from .gui import launch
                launch(cfg, rows, store, images)
            else:
                from .export import export_examples
                print(f'Exported {export_examples(cfg, rows, store, images, args.destination)} examples')
        finally:
            store.close()
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(2, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
