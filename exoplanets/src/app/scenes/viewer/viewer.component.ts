import {
  Component,
  ElementRef,
  OnInit,
  ViewChild,
  AfterViewInit,
} from '@angular/core';
import * as THREE from 'three';
import { OrbitControls } from 'three-stdlib';
import {
  CSS2DRenderer,
  CSS2DObject,
} from 'three/examples/jsm/renderers/CSS2DRenderer.js';
import { DataService } from '../../services/data/data.service';
import { ButtonModule } from 'primeng/button';
import { TableModule } from 'primeng/table';
import { IconFieldModule } from 'primeng/iconfield';
import { InputIconModule } from 'primeng/inputicon';
import { DialogModule } from 'primeng/dialog';
import { Dialog } from 'primeng/dialog';
import { InputTextModule } from 'primeng/inputtext';
import { UploaderComponent } from '../../shared/uploader/uploader.component';
import { UploadsService } from '../../services/uploads/uploads.service';
import { DatePipe } from '@angular/common';
import { SliderModule } from 'primeng/slider';
import { FormsModule } from '@angular/forms';
import { PreloaderComponent } from '../../shared/preloader/preloader.component';
import { Table } from 'primeng/table';
import { TooltipModule } from 'primeng/tooltip';
import { HeaderComponent } from '../../shared/header/header.component';
@Component({
  selector: 'app-viewer',
  imports: [ButtonModule,TableModule,IconFieldModule,InputIconModule,Dialog, ButtonModule, InputTextModule,
    UploaderComponent, DatePipe,SliderModule,FormsModule, PreloaderComponent,HeaderComponent
  ],
  standalone: true,
  templateUrl: './viewer.component.html',
  styleUrl: './viewer.component.scss',
})
export class ViewerComponent implements OnInit, AfterViewInit {
  @ViewChild('container', { static: true })
  
  containerRef!: ElementRef<HTMLDivElement>;

  private scene!: THREE.Scene;
  private camera!: THREE.PerspectiveCamera;
  private renderer!: THREE.WebGLRenderer;
  private labelRenderer!: CSS2DRenderer;
  private controls!: OrbitControls;
  private planets: any = [];
  data: any = [];
  uploads: any = [];
  private raycaster = new THREE.Raycaster();
  private mouse = new THREE.Vector2();
  viewing:boolean = false
  constructor(private ds: DataService,private us:UploadsService) {}
  canvas_width:number = 0
  canvas_height:number = 0
  selected_item:any=null
  showItems:boolean=true
  visible: boolean = false;
  loading: boolean = true;
  probability:number=10

  @ViewChild('dt2') dt2!: Table;
  @ViewChild('dt2', { read: ElementRef }) tableRef!: ElementRef;

  ngOnInit(): void {
    const htmlElement = document.querySelector('html');
    if (htmlElement) {
      htmlElement.classList.toggle('my-app-dark'); // Toggle the dark mode class
    }
    this.refresh();
    this.getUploadsData()
  }
  refresh() {
    this.ds.getNear().subscribe(
      (res: any) => {
        console.log(res);
        this.data = res.data;
        this.initScene();
        this.animate();
        window.addEventListener('resize', this.onResize);
        this.loading=false
        this.renderer.domElement.addEventListener(
          'click',
          this.onMouseClick.bind(this)
        );

        
      },
      (err: any) => {
        console.log(err);
        this.loading =false
      }
    );
  }
  ngAfterViewInit(): void {
    //this.initScene();
    //this.animate();
    //window.addEventListener('resize', this.onResize);
  }

  ngOnDestroy(): void {
    window.removeEventListener('resize', this.onResize);
    this.controls?.dispose();
    if (this.containerRef?.nativeElement) {
      this.containerRef.nativeElement.innerHTML = '';
    }
  }

  private initScene(): void {
    const width = this.containerRef.nativeElement.clientWidth;
    const height = this.containerRef.nativeElement.clientHeight;
    this.canvas_width = width
    this.canvas_height = height
    // Escena
    this.scene = new THREE.Scene();
    //FONDO

    // Cámara
    this.camera = new THREE.PerspectiveCamera(75, width / height, 0.1, 1000);
    this.camera.position.z = 25;

    // Renderers
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setSize(width, height);

    this.labelRenderer = new CSS2DRenderer();
    this.labelRenderer.setSize(width, height);
    this.labelRenderer.domElement.style.position = 'absolute';
    this.labelRenderer.domElement.style.top = '0px';
    this.labelRenderer.domElement.style.pointerEvents = 'none';
    this.labelRenderer.domElement.style.color = 'white';

    // Agregar al DOM
    this.containerRef.nativeElement.appendChild(this.renderer.domElement);
    this.containerRef.nativeElement.appendChild(this.labelRenderer.domElement);

    // Controles
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.05;

    // Luces
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.5);
    this.scene.add(ambientLight);

    const pointLight = new THREE.PointLight(0xffffff, 1);
    pointLight.position.set(10, 10, 10);
    this.scene.add(pointLight);
    const geometry = new THREE.PlaneGeometry(1000, 1000);
    const texture = new THREE.TextureLoader().load(
      '/assets/img/stellar_bg.jpg'
    );
    const material = new THREE.MeshBasicMaterial({
      map: texture,
      side: THREE.BackSide,
    });
    const backgroundPlane = new THREE.Mesh(geometry, material);
    backgroundPlane.position.z = -500; // ponerlo detrás de la cámara
    this.scene.add(backgroundPlane);
    // Planetas
    this.createPlanets();
  }
  private  getColor(disposition:string){
      let color: THREE.Color;
      if (disposition === 'CONFIRMED') {
        color = new THREE.Color(0x00FF00); // verde
      } else if (disposition === 'FALSE POSITIVE') {
        color = new THREE.Color(0xFF0000); // rojo
      } else {
        color = new THREE.Color(0x0e40c9); // azul
      }
      return color
  }
  private createPlanets(): void {
    this.data.forEach((item: any, i: number) => {
      const radius = Math.random() * 0.5 + 0.2;

      // Color según disposición
      let color: THREE.Color;
      if (item.candidate.koi_disposition === 'CONFIRMED') {
        color = new THREE.Color(0x00FF00); // verde
      } else if (item.candidate.koi_disposition === 'FALSE POSITIVE') {
        color = new THREE.Color(0xFF0000); // rojo
      } else {
        color = new THREE.Color(0x0e40c9); // azul
      }

      // Mesh del candidato
      const geometry = new THREE.SphereGeometry(radius, 32, 32);
      const material = new THREE.MeshStandardMaterial({
        color: color,
        roughness: 0.2,
        emissive: color,
        emissiveIntensity: 0.1,
        metalness: 0.2,
      });
      const planetMesh = new THREE.Mesh(geometry, material);
      planetMesh.position.set(
        item.candidate.PC1,
        item.candidate.PC2,
        item.candidate.PC3
      );
      this.scene.add(planetMesh);

      // Label del candidato
      const div = document.createElement('div');
      div.className = 'planet-label';
      div.textContent =
        item.candidate.kepler_name && item.candidate.kepler_name !== 'nan'
          ? item.candidate.kepler_name
          : item.candidate.kepid;
      const label = new CSS2DObject(div);
      label.position.set(0, radius + 0.2, 0);
      planetMesh.add(label);

      // Array de vecinos y líneas
      const neighbors: { mesh: THREE.Mesh; line: THREE.Line }[] = [];

      item.nearest.forEach((neighbor: any) => {
        // Mesh vecino
        const nRadius = 0.25;
        const nColor = this.getColor(neighbor.koi_disposition)
        const nGeo = new THREE.SphereGeometry(nRadius, 32, 32);
        const nMat = new THREE.MeshStandardMaterial({
          color: nColor,
          roughness: 0.5,
        });
        const neighborMesh = new THREE.Mesh(nGeo, nMat);
        neighborMesh.position.set(neighbor.PC1, neighbor.PC2, neighbor.PC3);
        neighborMesh.visible = false; // oculto
        this.scene.add(neighborMesh);

        // Label vecino
        const nDiv = document.createElement('div');
        nDiv.className = 'planet-label';
        nDiv.textContent = `${
          neighbor.kepler_name || neighbor.kepid
        } (dist=${neighbor.distance.toFixed(2)})`;
        const nLabel = new CSS2DObject(nDiv);
        nLabel.position.set(0, nRadius + 0.2, 0);
        neighborMesh.add(nLabel);

        // Línea candidato ↔ vecino
        const points = [
          new THREE.Vector3(
            item.candidate.PC1,
            item.candidate.PC2,
            item.candidate.PC3
          ),
          new THREE.Vector3(neighbor.PC1, neighbor.PC2, neighbor.PC3),
        ];
        const lineGeo = new THREE.BufferGeometry().setFromPoints(points);
        const lineMat = new THREE.LineBasicMaterial({ color: 0xffffff });
        const line = new THREE.Line(lineGeo, lineMat);
        line.visible = false; // oculto
        this.scene.add(line);

        neighbors.push({ mesh: neighborMesh, line });
      });

      // Guardar en this.planets
      this.planets.push({
        mesh: planetMesh,
        label,
        data: item,
        neighbors,
        neighborsVisible: false, // estado toggle
      });
    });
    console.log(this.planets);
  }

  private animate = () => {
    requestAnimationFrame(this.animate);

    this.planets.forEach(({ mesh }: any) => {
      mesh.rotation.y += 0.005;
    });

    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    this.labelRenderer.render(this.scene, this.camera);
  };

  private onResize = () => {
    const width = this.containerRef.nativeElement.clientWidth;
    const height = this.containerRef.nativeElement.clientHeight;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height);
    this.labelRenderer.setSize(width, height);
  };

  private onMouseClick(event: MouseEvent): void {
    // Coordenadas normalizadas
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
    this.mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

    this.raycaster.setFromCamera(this.mouse, this.camera);

    const intersects = this.raycaster.intersectObjects(
      this.planets.map((p: any) => p.mesh)
    );

    if (intersects.length > 0) {
      const planet = intersects[0].object;
      const planetData = this.planets.find((p: any) => p.mesh === planet);
      if (!planetData || !planetData.neighbors) return;
      this.showPlanet(planetData)
      console.log(planetData,"PLANET DATA")
      this.selected_item = planetData.data
      setTimeout(() => {
        if (!this.tableRef?.nativeElement) return;
        const rows = this.tableRef.nativeElement.querySelectorAll('tbody tr');

        const index = this.data.findIndex(
          (d:any) => d.candidate.kepid === this.selected_item.candidate.kepid
        );

        if (index >= 0 && rows[index]) {
          rows[index].scrollIntoView({ behavior: 'smooth', block: 'center' });
        }
      });
      
    }
  }
  showPlanet(planetData:any){
    // Ocultar todo excepto este planeta + sus vecinos
      this.toggleViewAll(false);

      planetData.mesh.visible = true; // candidato
      planetData.label.visible = true;

      planetData.neighborsVisible = true;
      planetData.neighbors.forEach((n: any) => {
        n.mesh.visible = true;
        n.line.visible = true;
      });

      // Calcular centroide de candidato + vecinos
      const points: THREE.Vector3[] = [
        planetData.mesh.position.clone(),
        ...planetData.neighbors.map((n: any) => n.mesh.position.clone()),
      ];
      const center = new THREE.Vector3();
      points.forEach((p) => center.add(p));
      center.divideScalar(points.length);

      // Animar cámara hacia el centroide
      this.viewing=true
      this.moveCameraTo(center, 10); // distancia 10 arbitraria
  }
  toggleViewAll(visible: boolean): void {
    this.planets.forEach((planet: any) => {
      planet.mesh.visible = visible;
      planet.label.visible = visible;

      // Ocultar siempre los vecinos/líneas en modo "all"
      planet.neighbors.forEach((n: any) => {
        n.mesh.visible = false;
        n.line.visible = false;
      });

      planet.neighborsVisible = false;
    });

    if (visible) {
      // Regresar la cámara a posición general
      this.moveCameraTo(new THREE.Vector3(0, 0,0), 50);
      //this.selected_item=null
      console.log("TEST")
      this.viewing=false
    }else{
      
    }


  }
  private moveCameraTo(target: THREE.Vector3, distance: number): void {
    // Vector dirección desde target hacia cámara
    const direction = new THREE.Vector3()
      .subVectors(this.camera.position, this.controls.target)
      .normalize();

    // Nueva posición
    const newPos = target.clone().add(direction.multiplyScalar(distance));

    // Animar con GSAP (puedes usar otra lib si no tienes GSAP)
    // Si no quieres GSAP, puedes asignar directo:
    this.camera.position.copy(newPos);
    this.controls.target.copy(target);
    this.controls.update();
  }
  onRowSelect(event:any){
    this.toggleViewAll(true)
    let item = event.data
    const planetData = this.planets.find((p: any) => p.data.candidate.id === item.candidate.id);
    console.log(planetData)
    this.showPlanet(planetData)
    console.log(this.selected_item)
    this.probability = this.selected_item.candidate.probability * 100
  }
  onRowUnselect(event: any) {
     this.toggleViewAll(true)
  }
  showDialog() {
      this.visible = true;
  }
  getUploadsData(){
      this.loading =true
      this.us.getAll().subscribe((res:any)=>{
        console.log(res)
        this.uploads = res.data
        this.loading =false
      },(err:any)=>{
        console.log(err)
        this.loading =false
      })
  }
  private clearPlanets(): void {
  this.planets.forEach((planet:any) => {
    // Remover neighbors
    planet.neighbors.forEach((n:any) => {
      this.scene.remove(n.mesh);
      this.scene.remove(n.line);

      // Liberar geometría y materiales
      n.mesh.geometry.dispose();
      if (Array.isArray(n.mesh.material)) {
        n.mesh.material.forEach((m:any) => m.dispose());
      } else {
        n.mesh.material.dispose();
      }
      n.line.geometry.dispose();
      n.line.material.dispose();

      // Remover labels (CSS2D)
      planet.mesh.remove(n.mesh.children[0]); 
    });

    // Remover mesh principal
    this.scene.remove(planet.mesh);
    planet.mesh.geometry.dispose();
    if (Array.isArray(planet.mesh.material)) {
      planet.mesh.material.forEach((m:any) => m.dispose());
    } else {
      planet.mesh.material.dispose();
    }
    // Remover label principal
    planet.mesh.remove(planet.label);
  });

  // Limpiar array
  this.planets = [];
}
  load_csv(id:number){
    this.us.loadCSV(id).subscribe((res:any)=>{
      console.log(res)
      this.data = res.data
      this.clearPlanets(); 
      this.createPlanets()
      this.visible=false
    })
   }

}
